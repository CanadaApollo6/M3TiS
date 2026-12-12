#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <linux/ioprio.h>
#include <linux/magic.h>
#include <liburing.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <sys/vfs.h>
#include <unistd.h>

_Static_assert(IOPRIO_CLASS_SHIFT == 13 && IOPRIO_CLASS_RT == 1 &&
               IOPRIO_CLASS_BE == 2 && IOPRIO_CLASS_IDLE == 3,
               "unexpected Linux I/O priority encoding");

// Set O_DIRECT on the opened inode. Retrying openat after O_CREAT | O_EXCL
// could select a different file or encounter the file we just created.
int m3tis_open_rw_at(int dir_fd, const char* path, int create) {
    int flags = O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK;
    return openat(dir_fd, path, flags | (create ? O_CREAT | O_EXCL : 0), 0600);
}

int m3tis_open_tmp_rw_at(int dir_fd) {
    int fd = openat(dir_fd, ".", O_RDWR | O_TMPFILE | O_EXCL | O_CLOEXEC, 0600);
    return fd < 0 ? -errno : fd;
}

int m3tis_unlink_at(int dir_fd, const char* name) {
    return unlinkat(dir_fd, name, 0) < 0 ? -errno : 0;
}

static int nocow_error(int err) {
    return err == ENOTTY || err == EOPNOTSUPP || err == EINVAL || err == EPERM || err == EACCES
        ? 0 : -err;
}

int m3tis_try_set_nocow(int fd) {
    unsigned long flags = 0;
    if (ioctl(fd, FS_IOC_GETFLAGS, &flags) < 0) return nocow_error(errno);
    const unsigned long compr_mask = FS_COMPR_FL | FS_NOCOMP_FL;
    if ((flags & (FS_NOCOW_FL | compr_mask)) == FS_NOCOW_FL) return 1;
    struct stat st;
    if (fstat(fd, &st) < 0) return -errno;
    if (!S_ISREG(st.st_mode) || st.st_size != 0) return 0;
    if (flags & compr_mask) {
        // Btrfs rejects NOCOW while an inherited compression flag is still set.
        flags &= ~compr_mask;
        if (ioctl(fd, FS_IOC_SETFLAGS, &flags) < 0) return nocow_error(errno);
    }
    flags |= FS_NOCOW_FL;
    if (ioctl(fd, FS_IOC_SETFLAGS, &flags) < 0) return nocow_error(errno);
    if (ioctl(fd, FS_IOC_GETFLAGS, &flags) < 0) return nocow_error(errno);
    return !!(flags & FS_NOCOW_FL);
}

int m3tis_fallocate_or_set_len(int fd, int64_t len) {
    if (len == 0) return 0;
    int rc;
    do {
        rc = posix_fallocate(fd, 0, len);
    } while (rc == EINTR);
    if (rc != EINVAL && rc != ENOSYS && rc != EOPNOTSUPP) return -rc;
    struct stat st;
    if (fstat(fd, &st) < 0) return -errno;
    if (st.st_size >= len) return 0;
    do {
        rc = ftruncate(fd, len);
    } while (rc < 0 && errno == EINTR);
    return rc < 0 ? -errno : 0;
}

int m3tis_disable_direct(int fd) {
    int flags = fcntl(fd, F_GETFL);
    if (flags < 0) return -errno;
    if ((flags & O_DIRECT) && fcntl(fd, F_SETFL, flags & ~O_DIRECT) < 0) return -errno;
    return 0;
}

int m3tis_is_tmpfs(int fd) {
    struct statfs fs;
    return fstatfs(fd, &fs) < 0 ? -errno : fs.f_type == TMPFS_MAGIC;
}

int m3tis_probe_direct(int fd) {
    int flags = fcntl(fd, F_GETFL);
    if (flags < 0) return -errno;
    if (fcntl(fd, F_SETFL, flags | O_DIRECT) < 0)
        return errno == EINVAL || errno == EOPNOTSUPP ? 0 : -errno;

    _Alignas(4096) char page[4096];
    ssize_t n;
    do {
        n = pread(fd, page, sizeof(page), 0);
    } while (n < 0 && errno == EINTR);
    if (n >= 0) return 1;
    int err = errno;
    if (fcntl(fd, F_SETFL, flags) < 0) return -errno;
    return err == EINVAL || err == EOPNOTSUPP ? 0 : -err;
}

typedef struct {
    struct io_uring ring;
    int registered_bufs;
    int sqpoll;
} m3tis_uring_t;

m3tis_uring_t* m3tis_uring_init_flags(unsigned entries, int want_sqpoll, int single_issuer, int* out_errno) {
    m3tis_uring_t* h = (m3tis_uring_t*)calloc(1, sizeof(m3tis_uring_t));
    if (!h) {
        if (out_errno) *out_errno = ENOMEM;
        return NULL;
    }
    struct io_uring_params params;
    memset(&params, 0, sizeof(params));
    int ret = -EINVAL;

    if (want_sqpoll) {
        params.flags = IORING_SETUP_SQPOLL;
        params.sq_thread_idle = 2000; // 2ms idle poll before kernel thread sleeps
        ret = io_uring_queue_init_params(entries, &h->ring, &params);
        if (ret == 0) {
            h->sqpoll = 1;
        } else {
            memset(&params, 0, sizeof(params));
        }
    }

    if (ret != 0) {
        // Modern low-overhead single-issuer cooperative taskrun (Linux 6.0+ / 7.2)
        if (single_issuer) params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN;
        ret = io_uring_queue_init_params(entries, &h->ring, &params);
        if (ret != 0 && single_issuer) {
            memset(&params, 0, sizeof(params));
            ret = io_uring_queue_init_params(entries, &h->ring, &params);
        }
    }
    if (ret != 0) {
        if (out_errno) *out_errno = -ret;
        free(h);
        return NULL;
    }
    // Bounded waits rely on IORING_FEAT_EXT_ARG (Linux 5.11+, backported to 5.10 LTS)
    // so liburing never queues internal LIBURING_UDATA_TIMEOUT SQEs into the shared ring.
    if (!(h->ring.features & IORING_FEAT_EXT_ARG)) {
        io_uring_queue_exit(&h->ring);
        free(h);
        if (out_errno) *out_errno = EOPNOTSUPP;
        return NULL;
    }
    return h;
}

int m3tis_uring_cancel_all(m3tis_uring_t* h, uint64_t user_data) {
    struct io_uring_sqe* sqe = io_uring_get_sqe(&h->ring);
    if (!sqe) return -EBUSY;
    io_uring_prep_cancel64(sqe, 0, IORING_ASYNC_CANCEL_ALL | IORING_ASYNC_CANCEL_ANY);
    io_uring_sqe_set_data64(sqe, user_data);
    int ret = io_uring_submit(&h->ring);
    // Reserve EBUSY for the case where no cancel CQE is owed.
    return ret == -EBUSY ? -EAGAIN : ret;
}

int m3tis_uring_cancel_one(m3tis_uring_t* h, uint64_t target_ud, uint64_t cancel_ud) {
    struct io_uring_sqe* sqe = io_uring_get_sqe(&h->ring);
    if (!sqe) return -EBUSY;
    io_uring_prep_cancel64(sqe, target_ud, 0);
    io_uring_sqe_set_data64(sqe, cancel_ud);
    int ret = io_uring_submit(&h->ring);
    // Reserve EBUSY for the case where no cancel CQE is owed.
    return ret == -EBUSY ? -EAGAIN : ret;
}

int m3tis_uring_is_sqpoll(const m3tis_uring_t* h) {
    return h ? h->sqpoll : 0;
}

void m3tis_uring_destroy(m3tis_uring_t* h) {
    if (!h) return;
    if (h->registered_bufs) {
        io_uring_unregister_buffers(&h->ring);
    }
    io_uring_queue_exit(&h->ring);
    free(h);
}

int m3tis_uring_register_buffers(m3tis_uring_t* h, void* const* ptrs, const size_t* lens, unsigned count) {
    if (!h || count == 0) return -EINVAL;
    struct iovec* iovs = (struct iovec*)calloc(count, sizeof(struct iovec));
    if (!iovs) return -ENOMEM;
    for (unsigned i = 0; i < count; ++i) {
        iovs[i].iov_base = ptrs[i];
        iovs[i].iov_len = lens[i];
    }
    int ret = io_uring_register_buffers(&h->ring, iovs, count);
    free(iovs);
    if (ret == 0) h->registered_bufs = 1;
    return ret;
}

int m3tis_uring_queue_read_prio(
    m3tis_uring_t* h,
    int fd,
    void* buf,
    unsigned len,
    uint64_t offset,
    uint64_t user_data,
    int fixed_buf_idx,
    uint16_t ioprio
) {
    struct io_uring_sqe* sqe = io_uring_get_sqe(&h->ring);
    if (!sqe) return -EBUSY;
    if (fixed_buf_idx >= 0 && h->registered_bufs) {
        io_uring_prep_read_fixed(sqe, fd, buf, len, offset, fixed_buf_idx);
    } else {
        io_uring_prep_read(sqe, fd, buf, len, offset);
    }
    sqe->ioprio = ioprio;
    io_uring_sqe_set_data64(sqe, user_data);
    return 0;
}

int m3tis_uring_queue_read(m3tis_uring_t* h, int fd, void* buf, unsigned len,
                           uint64_t offset, uint64_t user_data, int fixed_buf_idx) {
    return m3tis_uring_queue_read_prio(h, fd, buf, len, offset, user_data, fixed_buf_idx, 0);
}

int m3tis_uring_queue_write_prio(m3tis_uring_t* h, int fd, const void* buf, unsigned len,
                                 uint64_t offset, uint64_t user_data, int fixed_buf_idx,
                                 uint16_t ioprio) {
    struct io_uring_sqe* sqe = io_uring_get_sqe(&h->ring);
    if (!sqe) return -EBUSY;
    if (fixed_buf_idx >= 0 && h->registered_bufs) {
        io_uring_prep_write_fixed(sqe, fd, buf, len, offset, fixed_buf_idx);
    } else {
        io_uring_prep_write(sqe, fd, buf, len, offset);
    }
    sqe->ioprio = ioprio;
    io_uring_sqe_set_data64(sqe, user_data);
    return 0;
}

int m3tis_uring_queue_fsync(m3tis_uring_t* h, int fd, uint64_t user_data, int datasync) {
    struct io_uring_sqe* sqe = io_uring_get_sqe(&h->ring);
    if (!sqe) return -EBUSY;
    io_uring_prep_fsync(sqe, fd, datasync ? IORING_FSYNC_DATASYNC : 0);
    io_uring_sqe_set_data64(sqe, user_data);
    return 0;
}

unsigned m3tis_uring_sq_ready(const m3tis_uring_t* h) {
    return h ? io_uring_sq_ready(&h->ring) : 0;
}

int m3tis_uring_submit(m3tis_uring_t* h) {
    return io_uring_submit(&h->ring);
}

int m3tis_uring_submit_and_wait(m3tis_uring_t* h, unsigned wait_nr) {
    int ret;
    do {
        ret = io_uring_submit_and_wait(&h->ring, wait_nr);
    } while (ret == -EINTR);
    return ret;
}

static int consume_cqes(m3tis_uring_t* h, struct io_uring_cqe** cqes, unsigned got,
                        uint64_t* out_ud, int32_t* out_res) {
    for (unsigned i = 0; i < got; ++i) {
        out_ud[i] = io_uring_cqe_get_data64(cqes[i]);
        out_res[i] = cqes[i]->res;
    }
    if (got > 0) {
        io_uring_cq_advance(&h->ring, got);
    }
    return (int)got;
}

#define M3TIS_MAX_BATCH_SQES 256

// Reap up to `max_cqes` completions. If `wait_nr == 0`, strictly non-blocking user-space peek!
int m3tis_uring_reap(
    m3tis_uring_t* h,
    uint64_t* out_ud,
    int32_t* out_res,
    unsigned max_cqes,
    unsigned wait_nr
) {
    if (max_cqes == 0) return 0;
    struct io_uring_cqe* cqes[M3TIS_MAX_BATCH_SQES];
    unsigned cap = max_cqes > M3TIS_MAX_BATCH_SQES ? M3TIS_MAX_BATCH_SQES : max_cqes;
    unsigned got = io_uring_peek_batch_cqe(&h->ring, cqes, cap);
    if (got == 0 && wait_nr > 0) {
        struct io_uring_cqe* first = NULL;
        int ret;
        do {
            ret = io_uring_wait_cqe_nr(&h->ring, &first, wait_nr);
        } while (ret == -EINTR);
        if (ret < 0) return ret;
        got = io_uring_peek_batch_cqe(&h->ring, cqes, cap);
    }
    return consume_cqes(h, cqes, got, out_ud, out_res);
}

int m3tis_uring_reap_timeout(m3tis_uring_t* h, uint64_t* out_ud, int32_t* out_res,
                             unsigned max_cqes, unsigned wait_nr, uint64_t timeout_ns) {
    if (max_cqes == 0) return 0;
    struct io_uring_cqe* cqes[M3TIS_MAX_BATCH_SQES];
    unsigned cap = max_cqes > M3TIS_MAX_BATCH_SQES ? M3TIS_MAX_BATCH_SQES : max_cqes;
    unsigned got = io_uring_peek_batch_cqe(&h->ring, cqes, cap);
    if (got == 0 && wait_nr > 0) {
        if (timeout_ns == 0) return 0;
        if (!(h->ring.features & IORING_FEAT_EXT_ARG)) return -EOPNOTSUPP;
        struct __kernel_timespec ts = {
            .tv_sec = timeout_ns / 1000000000ULL,
            .tv_nsec = timeout_ns % 1000000000ULL,
        };
        struct io_uring_cqe* first = NULL;
        int ret = io_uring_wait_cqes(&h->ring, &first, wait_nr, &ts, NULL);
        if (ret < 0 && ret != -ETIME && ret != -EINTR) return ret;
        got = io_uring_peek_batch_cqe(&h->ring, cqes, cap);
    }
    return consume_cqes(h, cqes, got, out_ud, out_res);
}
