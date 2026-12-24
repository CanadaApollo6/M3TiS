use super::*;
use m3tis_cuda::exl3::{Codebook, Exl3ExpertsView, Exl3MoeKernels, Exl3MoeScratch, InputDType};
use m3tis_cuda::{CudaContext, DeviceBuf};
use m3tis_format::exl3_ref::{Exl3Codebook, decode_mul1_state, f32_to_bf16, reference_exl3_matvec_cb};
use std::collections::HashMap;
use std::time::{Duration, Instant};

unsafe extern "C" {
    /// Decodes `8 * n` states.
    fn m3tis_cpu_mul1_decode(states: *const u32, out: *mut f32, n: usize);
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as u32
    }

    fn normal(&mut self) -> f32 {
        (0..12).map(|_| self.next() as f32 / 4294967296.).sum::<f32>() - 6.
    }

    /// Binary16 scales with random signs and magnitudes within a factor of two of `size`.
    fn scales(&mut self, n: usize, size: f32) -> Vec<u16> {
        (0..n)
            .map(|_| {
                let v = size * (0.7 + (self.next() % 1000) as f32 / 1000.);
                let bits = v.to_bits();
                let half = ((bits >> 23) as i32 - 112) << 10 | (bits >> 13 & 0x3ff) as i32;
                half as u16 | ((self.next() & 1) << 15) as u16
            })
            .collect()
    }
}

/// An expert whose activations have the size real ones do: SwiGLU inputs of a few units.
struct Expert {
    k2: [usize; 3],
    trellis: [Vec<u32>; 3],
    suh: [Vec<u16>; 3],
    svh: [Vec<u16>; 3],
}

impl Expert {
    fn new(rng: &mut Rng, dims: usize, inter: usize, k2: [usize; 3]) -> Self {
        let shape = [(dims, inter), (dims, inter), (inter, dims)];
        Self {
            k2,
            trellis: std::array::from_fn(|m| (0..dims * inter / 64 * k2[m]).map(|_| rng.next()).collect()),
            suh: shape.map(|(k, _)| rng.scales(k, 1.)),
            svh: shape.map(|(k, n)| rng.scales(n, 1.5 / (k as f32).sqrt())),
        }
    }

    fn job(&self) -> CpuMul1Job {
        CpuMul1Job {
            gate: self.trellis[0].as_ptr(),
            up: self.trellis[1].as_ptr(),
            down: self.trellis[2].as_ptr(),
            suh_g: self.suh[0].as_ptr(),
            suh_u: self.suh[1].as_ptr(),
            svh_g: self.svh[0].as_ptr(),
            svh_u: self.svh[1].as_ptr(),
            suh_d: self.suh[2].as_ptr(),
            svh_d: self.svh[2].as_ptr(),
            k2: self.k2.map(|k| k as u32),
            rows: 0,
            row_idx: [0; MAX_ROWS],
            out_slot: [0; MAX_ROWS],
        }
    }

    fn matvec(&self, m: usize, x: &[f32], n: usize) -> Vec<f32> {
        let bytes: Vec<u8> = self.trellis[m].iter().flat_map(|w| w.to_le_bytes()).collect();
        reference_exl3_matvec_cb(x, &bytes, self.k2[m], &self.suh[m], &self.svh[m], x.len(), n, Exl3Codebook::Mul1)
    }

    fn reference(&self, x: &[f32], inter: usize, limit: f32) -> Vec<f32> {
        let (g, u) = (self.matvec(0, x, inter), self.matvec(1, x, inter));
        let act: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(&g, &u)| {
                let (mut g, mut u) = (g as f64, u as f64);
                if limit > 0. {
                    (g, u) = (g.min(limit as f64), u.clamp(-limit as f64, limit as f64));
                }
                (g / (1. + (-g).exp()) * u) as f32
            })
            .collect();
        self.matvec(2, &act, x.len())
    }
}

fn input(rng: &mut Rng, n: usize) -> Vec<u16> {
    (0..n).map(|_| f32_to_bf16(rng.normal())).collect()
}

fn widen(x: &[u16]) -> Vec<f32> {
    x.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
}

struct Parity {
    max_abs: f64,
    rel_rms: f64,
    min_cos: f64,
}

impl std::fmt::Display for Parity {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "max_abs {:.2e}, rel_rms {:.2e}, min_cos {:.9}", self.max_abs, self.rel_rms, self.min_cos)
    }
}

impl Parity {
    fn new() -> Self {
        Self { max_abs: 0., rel_rms: 0., min_cos: 1. }
    }

    fn add(&mut self, a: &[f32], b: &[f32]) {
        let (mut aa, mut bb, mut ab, mut dd) = (0f64, 0f64, 0f64, 0f64);
        for (&a, &b) in a.iter().zip(b) {
            let (a, b) = (a as f64, b as f64);
            self.max_abs = self.max_abs.max((a - b).abs());
            (aa, bb, ab, dd) = (aa + a * a, bb + b * b, ab + a * b, dd + (a - b) * (a - b));
        }
        assert!(aa > 0. && bb > 0. && dd.is_finite());
        self.rel_rms = self.rel_rms.max((dd / bb).sqrt());
        self.min_cos = self.min_cos.min(ab / (aa * bb).sqrt());
    }
}

#[test]
fn every_state_decodes_like_the_reference() {
    let states: Vec<u32> = (0..65536).collect();
    let mut got = vec![0f32; states.len()];
    unsafe { m3tis_cpu_mul1_decode(states.as_ptr(), got.as_mut_ptr(), states.len() / 8) };
    let diffs = states.iter().zip(&got).filter(|(s, v)| v.to_bits() != decode_mul1_state(**s).to_bits()).count();
    println!("CPU MUL1 decoder: {diffs} diffs in {} states", states.len());
    assert_eq!(diffs, 0);
}

/// The CPU kernel against the GPU kernels of a verify wave, at Ornith's expert size, 1 to 8 rows.
#[test]
fn matches_the_gpu_kernel() {
    let ctx = CudaContext::new(0).unwrap();
    let s = ctx.stream().unwrap();
    let kernels = Exl3MoeKernels::load(&ctx).unwrap();
    let upload = |bytes: &[u8]| -> DeviceBuf {
        let buf = ctx.alloc_device(bytes.len()).unwrap();
        unsafe { s.htod_async(buf.ptr(), bytes.as_ptr(), bytes.len()).unwrap() };
        s.synchronize().unwrap();
        buf
    };
    fn bytes<T>(v: &[T]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
    }
    let mut rng = Rng(0x243f_6a88);
    let mut engine = CpuMul1Engine::new(0);
    let widths = [[6; 3], [4; 3], [6, 4, 6], [4, 6, 4], [6; 3], [8, 5, 6]];
    for (dims, inter, limit) in [(3072, 1024, 0.), (3072, 1024, 1.5), (384, 256, 0.)] {
        let experts: Vec<Expert> = widths.iter().map(|&k2| Expert::new(&mut rng, dims, inter, k2)).collect();
        let slots = experts.len();
        let mut bufs = Vec::new();
        let mut table = |f: &dyn Fn(&Expert) -> &[u32]| {
            let ptrs: Vec<u64> = experts
                .iter()
                .map(|e| {
                    bufs.push(upload(bytes(f(e))));
                    bufs.last().unwrap().ptr()
                })
                .collect();
            bufs.push(upload(bytes(&ptrs)));
            bufs.last().unwrap().ptr()
        };
        let [gt_ptrs, ut_ptrs, dt_ptrs] =
            [table(&|e| &e.trellis[0]), table(&|e| &e.trellis[1]), table(&|e| &e.trellis[2])];
        let mut flat = |f: &dyn Fn(&Expert) -> &[u16]| {
            bufs.push(upload(bytes(&experts.iter().flat_map(|e| f(e).to_vec()).collect::<Vec<u16>>())));
            bufs.last().unwrap().ptr()
        };
        let [suh_g, suh_u, suh_d] = [flat(&|e| &e.suh[0]), flat(&|e| &e.suh[1]), flat(&|e| &e.suh[2])];
        let [svh_g, svh_u, svh_d] = [flat(&|e| &e.svh[0]), flat(&|e| &e.svh[1]), flat(&|e| &e.svh[2])];
        let [k2_g, k2_u, k2_d] = std::array::from_fn(|m| {
            bufs.push(upload(bytes(&experts.iter().map(|e| e.k2[m] as i32).collect::<Vec<_>>())));
            bufs.last().unwrap().ptr()
        });
        let view = Exl3ExpertsView {
            gt_ptrs, ut_ptrs, dt_ptrs, k2_g, k2_u, k2_d, suh_g, suh_u, svh_g, svh_u, suh_d, svh_d,
            experts: slots, dims, inter, swiglu_limit: limit, up_limit: 0., act_mode: 1, codebook: Codebook::Mul1,
        };
        let scratch = Exl3MoeScratch::alloc(&ctx, MAX_ROWS, slots, dims, inter, 4).unwrap();
        for rows in [1, 2, 3, 4, 5, 8] {
            let x = input(&mut rng, rows * dims);
            // Expert `e` serves every row but those with `row % (e + 2) == e + 1`.
            let mut picks = vec![-1i32; rows * slots];
            let mut jobs: Vec<CpuMul1Job> = experts.iter().map(Expert::job).collect();
            for row in 0..rows {
                for (e, job) in jobs.iter_mut().enumerate() {
                    if row % (e + 2) != e + 1 {
                        picks[row * slots + e] = e as i32;
                        job.push_row(row, row * slots + e);
                    }
                }
            }
            let mut cpu = vec![7f32; rows * slots * dims];
            unsafe { engine.submit_async(&x, dims, inter, limit, &jobs, &mut cpu) }.wait_async();

            let (d_x, d_picks) = (upload(bytes(&widen(&x))), upload(bytes(&picks)));
            let out = ctx.alloc_device(rows * dims * 4).unwrap();
            kernels
                .run_moe_ext(
                    &s, &view, &scratch, d_x.ptr(), dims, InputDType::F32, d_picks.ptr(), 0, out.ptr(), rows, slots,
                    true, rows * slots, false,
                )
                .unwrap();
            let mut gpu = vec![0f32; rows * slots * dims];
            unsafe { s.dtoh_async(gpu.as_mut_ptr().cast(), scratch.slot_y.ptr(), gpu.len() * 4).unwrap() };
            s.synchronize().unwrap();

            let mut all = Parity::new();
            for (p, (c, g)) in cpu.chunks_exact(dims).zip(gpu.chunks_exact(dims)).enumerate() {
                if picks[p] >= 0 {
                    all.add(c, g);
                } else {
                    assert!(c.iter().all(|&v| v == 7.), "a pick without a job was written");
                }
            }
            println!("{dims}x{inter} limit={limit} rows={rows}: CPU vs GPU {all}");
            assert!(all.rel_rms < 1e-3 && all.min_cos > 0.999_998, "{all}");
            if rows == 1 {
                let (mut on_cpu, mut on_gpu) = (Parity::new(), Parity::new());
                for (e, expert) in experts.iter().enumerate() {
                    let want = expert.reference(&widen(&x), inter, limit);
                    on_cpu.add(&cpu[e * dims..][..dims], &want);
                    on_gpu.add(&gpu[e * dims..][..dims], &want);
                }
                println!("  against FP64: CPU {on_cpu}, GPU {on_gpu}");
                assert!(on_cpu.rel_rms < 1.2 * on_gpu.rel_rms, "the CPU is less exact than the GPU");
            }
        }
    }
}

/// Results depend on the expert, its input and how many rows share a decode pass, not on the worker
/// count, on what else is in the batch, or on whether the workers were asleep.
#[test]
fn batches_do_not_depend_on_scheduling() {
    let (dims, inter) = (384, 256);
    let mut rng = Rng(0x1319_8a2e);
    let experts: Vec<Expert> =
        (0..MAX_JOBS).map(|i| Expert::new(&mut rng, dims, inter, [[6; 3], [4, 6, 6]][i % 2])).collect();
    let x = input(&mut rng, MAX_ROWS * dims);
    let mut jobs: Vec<CpuMul1Job> = experts.iter().map(Expert::job).collect();
    let mut slot = 0;
    for (i, job) in jobs.iter_mut().enumerate() {
        for r in 0..1 + i % MAX_ROWS {
            job.push_row((i + 3 * r) % MAX_ROWS, slot);
            slot += 1;
        }
    }
    let run = |engine: &mut CpuMul1Engine, jobs: &[CpuMul1Job]| {
        let mut out = vec![f32::NAN; slot * dims];
        drop(unsafe { engine.submit_async(&x, dims, inter, 0., jobs, &mut out) });
        out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    let want = run(&mut CpuMul1Engine::new(1), &jobs);
    assert!(want.iter().all(|&v| f32::from_bits(v).is_finite()));
    for threads in [0, 2, 5, 12] {
        let mut engine = CpuMul1Engine::new(threads);
        assert!(run(&mut engine, &[]).iter().all(|&v| f32::from_bits(v).is_nan()));
        for round in 0..200 {
            // Long enough that all workers sleep.
            if round % 20 == 0 {
                std::thread::sleep(Duration::from_millis(3));
            }
            let from = round * 7 % MAX_JOBS;
            let some = &jobs[from..(from + 1 + round % 9).min(MAX_JOBS)];
            let got = run(&mut engine, some);
            for job in some {
                for &s in job.out_slots() {
                    let range = s as usize * dims..(s as usize + 1) * dims;
                    assert!(got[range.clone()] == want[range], "threads={threads} round={round} slot={s}");
                }
            }
        }
        assert!(run(&mut engine, &jobs) == want, "threads={threads}");
    }
}

#[test]
fn settings_choose_the_policy() {
    let with = |set: &[(&str, &str)]| {
        let set: HashMap<String, String> = set.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        CpuMul1Engine::configured(|name| set.get(name).cloned())
    };
    let (policy, engine) = with(&[]).unwrap();
    assert_eq!(policy, Policy::default());
    assert!(policy.adaptive);
    assert!((1..=6).contains(&engine.num_threads()));
    assert!(with(&[("M3TIS_CPU_MUL1", "0")]).is_none());
    assert!(with(&[("M3TIS_CPU_MUL1_SHARE", "0")]).is_none());
    let (policy, engine) = with(&[
        ("M3TIS_CPU_MUL1", "1"),
        ("M3TIS_CPU_MUL1_SHARE", "0.25"),
        ("M3TIS_CPU_MUL1_MIN_MISSES", "7"),
        ("M3TIS_CPU_MUL1_THREADS", "2"),
    ])
    .unwrap();
    assert_eq!((policy.share, policy.min_misses, engine.num_threads()), (0.25, 7, 2));
    assert!(!policy.adaptive, "the guard may not change a share the user chose");
    // Nonsense falls back to the defaults, and a share is a fraction.
    let (policy, _) = with(&[("M3TIS_CPU_MUL1_SHARE", "nan"), ("M3TIS_CPU_MUL1_MIN_MISSES", "-3")]).unwrap();
    assert_eq!(policy, Policy::default());
    assert_eq!(with(&[("M3TIS_CPU_MUL1_SHARE", "3")]).unwrap().0.share, 1.);
}

/// Microseconds PCIe needs for one of Ornith's experts.
const EXPERT_US: f64 = 165.;
const EXPERT: usize = (EXPERT_US * Guard::PCIE_BYTES_PER_US) as usize;

/// Runs `layers` layers of `misses` experts each. `idle` is how long the GPU waits for a CPU that takes
/// the given number of them. Returns the time saved and the time idled, in microseconds.
fn guarded(guard: &mut Guard, layers: usize, misses: usize, mut idle: impl FnMut(usize) -> f64) -> (f64, f64) {
    let (mut saved, mut idled) = (0., 0.);
    for _ in 0..layers {
        let cpu = (guard.share() * misses as f64) as usize;
        if cpu == 0 {
            guard.rested();
            continue;
        }
        let us = idle(cpu);
        guard.ran(cpu * EXPERT, us);
        (saved, idled) = (saved + cpu as f64 * EXPERT_US, idled + us);
    }
    (saved, idled)
}

#[test]
fn guard_keeps_the_full_share_on_a_quiet_machine() {
    let mut guard = Guard::new(Policy::default());
    // Now and then both sides miss each other by a little, and once the scheduler takes a core away.
    let mut layer = 0;
    guarded(&mut guard, 10_000, 8, |_| {
        layer += 1;
        [0., 20., 0., 60.][layer % 4]
    });
    assert_eq!(guard.share(), Policy::default().share);
    guard.ran(3 * EXPERT, 2000.);
    assert!(guard.share() > 0.2, "one stall must not stop the CPU");
    guarded(&mut guard, 2000, 8, |_| 0.);
    assert_eq!(guard.share(), Policy::default().share);
}

#[test]
fn guard_stops_a_cpu_that_holds_up_the_gpu_and_tries_again_later() {
    let mut guard = Guard::new(Policy::default());
    guarded(&mut guard, 30, 8, |_| 1000.);
    assert!(guard.share() * 8. < 1., "it still gets an expert");
    // It stays off but for a rare try: 3 us of idling per layer.
    let layers = 100_000;
    let (saved, idled) = guarded(&mut guard, layers, 8, |_| 1000.);
    assert!(idled > 0., "it never tried again");
    assert!(idled < saved / 8. + 3.1 * layers as f64, "idled {idled} us for {saved} us");
    // The other programs stop. Back at the full share within the documented floor's worth of layers.
    guarded(&mut guard, 6000, 8, |_| 0.);
    assert_eq!(guard.share(), Policy::default().share);
}

/// A CPU that keeps up with some experts but not with the full share gets those it keeps up with.
#[test]
fn guard_settles_on_the_share_a_half_busy_machine_can_take() {
    let mut guard = Guard::new(Policy::default());
    let (saved, idled) = guarded(&mut guard, 20_000, 10, |cpu| if cpu > 2 { 500. } else { 0. });
    let per_layer = saved / EXPERT_US / 20_000.;
    assert!((1.9..2.4).contains(&per_layer), "{per_layer} experts per layer");
    assert!(idled < saved / 6., "idled {idled} us for {saved} us");
}

/// The bound in [`Guard`]'s documentation, for a machine that changes its mind at random.
#[test]
fn guard_bounds_the_loss() {
    let mut rng = Rng(0xa409_3822);
    for run in 0..200 {
        let mut guard = Guard::new(Policy::default());
        let (mut saved, mut idled, mut layers) = (0., 0., 0);
        let worst = 200. + 20. * run as f64;
        for _ in 0..rng.next() % 40 {
            let (n, misses) = (rng.next() as usize % 400, 3 + rng.next() as usize % 10);
            let busy = rng.next() as f64 / 4294967296.;
            let (s, i) = guarded(&mut guard, n, misses, |_| {
                if (rng.next() as f64) < busy * 4294967296. { worst * rng.next() as f64 / 4294967296. } else { 0. }
            });
            (saved, idled, layers) = (saved + s, idled + i, layers + n);
        }
        let once = 2. * Policy::default().share / Guard::DEBIT;
        assert!(idled <= saved / 8. + 3. * layers as f64 + once, "run {run}: idled {idled} us, saved {saved} us");
    }
}

#[test]
fn guard_leaves_a_chosen_share_alone() {
    let mut guard = Guard::new(Policy { share: 0.3, adaptive: false, ..Policy::default() });
    for _ in 0..1000 {
        guard.ran(EXPERT, 5000.);
        assert_eq!(guard.share(), 0.3);
        guard.rested();
        assert_eq!(guard.share(), 0.3);
    }
}

/// CPUs in a sysfs or procfs list such as `0-3,8`.
fn cpu_list(list: &str) -> Vec<usize> {
    list.trim()
        .split(',')
        .flat_map(|part| {
            let (a, b) = part.split_once('-').unwrap_or((part, part));
            a.parse().unwrap()..=b.parse::<usize>().unwrap()
        })
        .collect()
}

#[test]
fn workers_stay_on_performance_cores() {
    let Ok(fast) = std::fs::read_to_string("/sys/devices/cpu_core/cpus") else {
        println!("not a hybrid CPU: nothing to check");
        return;
    };
    let fast = cpu_list(&fast);
    let tasks = || -> Vec<_> {
        std::fs::read_dir("/proc/self/task").unwrap().map(|t| t.unwrap().path()).collect()
    };
    let pinned = |threads: usize| {
        // A joined worker of an earlier pool can stay listed for a moment.
        let old = tasks();
        let engine = CpuMul1Engine::new(threads);
        let count = engine.num_threads();
        // Workers pin and then name themselves when they start.
        for _ in 0..1000 {
            let cpus: Vec<Vec<usize>> = tasks()
                .iter()
                .filter(|t| !old.contains(t))
                .filter_map(|t| std::fs::read_to_string(t.join("status")).ok())
                .filter(|status| status.starts_with("Name:\tm3tis-mul1\n"))
                .map(|status| {
                    cpu_list(status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:\t")).unwrap())
                })
                .collect();
            if cpus.len() == count {
                return cpus;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("{count} workers did not start");
    };
    let core = |cpu: usize| {
        cpu_list(
            &std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")).unwrap(),
        )[0]
    };
    for threads in [0, 5, 64] {
        let cpus = pinned(threads);
        println!("{threads} asked: workers on {cpus:?}, P-cores {fast:?}");
        for worker in &cpus {
            assert!(worker.iter().all(|c| fast.contains(c)), "a worker may run on an E-core");
            let siblings = fast.iter().filter(|&&c| core(c) == core(worker[0]));
            assert!(worker.iter().eq(siblings), "a worker needs both threads of one core");
        }
        let mut cores: Vec<_> = cpus.iter().map(|c| core(c[0])).collect();
        cores.sort();
        cores.dedup();
        let all: std::collections::BTreeSet<_> = fast.iter().map(|&c| core(c)).collect();
        assert_eq!(cores.len(), cpus.len().min(all.len()), "workers share a core while another is free");
    }
}

/// Decoded GB/s at Ornith's expert size and 3 bpw, for `Policy` and the worker count.
#[test]
#[ignore = "CPU benchmark"]
fn cpu_mul1_bench() {
    let (dims, inter) = (3072, 1024);
    let mut rng = Rng(0x0370_7344);
    let experts: Vec<Expert> = (0..64).map(|_| Expert::new(&mut rng, dims, inter, [6; 3])).collect();
    let gb = (3 * dims * inter * 3 / 8) as f64 / 1e9;
    let x = input(&mut rng, MAX_ROWS * dims);
    for threads in [1, 4, 5, 6, 8, 12] {
        let mut engine = CpuMul1Engine::new(threads);
        for (count, rows) in [(1, 1), (1, 2), (2, 1), (2, 2), (4, 1), (4, 2), (4, 3), (4, 4)] {
            let mut out = vec![0f32; count * rows * dims];
            let mut us = Vec::new();
            for round in 0..120 {
                // Fresh experts each time: the weights of a miss come from memory, not from a cache.
                let jobs: Vec<CpuMul1Job> = (0..count)
                    .map(|j| {
                        let mut job = experts[(round * count + j) % experts.len()].job();
                        (0..rows).for_each(|r| job.push_row(r, j * rows + r));
                        job
                    })
                    .collect();
                let t = Instant::now();
                unsafe { engine.submit_async(&x, dims, inter, 0., &jobs, &mut out) }.wait_async();
                us.push(t.elapsed().as_secs_f64() * 1e6);
            }
            us.sort_by(f64::total_cmp);
            let rate = |us: f64| gb * count as f64 / us * 1e6;
            println!(
                "{threads:2} workers, {count} experts x {rows} rows: median {:6.0} us {:5.1} GB/s, best {:5.1} GB/s",
                us[60], rate(us[60]), rate(us[0])
            );
        }
    }
}
