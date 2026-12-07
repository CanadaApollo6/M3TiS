use m3tis_models::inkling2::Inkling2Config;
use m3tis_models::inkling2_dspark::Inkling2DSparkConfig;
use std::fs;
use std::path::PathBuf;

struct ConfigDir(PathBuf);

impl ConfigDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("m3tis-{name}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for ConfigDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const CONFIG: &str = include_str!("fixtures/inkling2-small.json");

#[test]
fn small_has_one_visit_per_physical_layer() {
    let dir = ConfigDir::new("inkling-small-config");
    let with_null = CONFIG.replace(
        "\"hidden_size\": 4608,",
        "\"hidden_size\": 4608, \"loop_config\": null,",
    );
    for json in [CONFIG, &with_null] {
        fs::write(dir.0.join("config.json"), json).unwrap();
        let cfg = Inkling2Config::from_ckpt_dir(&dir.0).unwrap();
        assert!(!cfg.has_loop());
        assert_eq!(
            (cfg.core_start, cfg.core_end, cfg.num_passes, cfg.gate_rank),
            (0, 0, 1, 0)
        );
        assert_eq!(
            cfg.visits(),
            (0..48).map(|layer| (layer, 0)).collect::<Vec<_>>()
        );
        assert_eq!(
            (cfg.num_experts, cfg.top_k, cfg.hidden, cfg.inter),
            (384, 8, 4608, 2304)
        );
    }
}

#[test]
fn small_dspark_uses_five_layers_and_eight_backbone_taps() {
    let dir = ConfigDir::new("inkling-small-mtp");
    fs::write(dir.0.join("config.json"), CONFIG).unwrap();
    let cfg = Inkling2DSparkConfig::from_config_json(&dir.0, 200_058, 30.0)
        .unwrap()
        .unwrap();
    assert_eq!(cfg.num_layers, 5);
    assert_eq!(cfg.target_layer_ids, [5, 11, 17, 23, 29, 35, 41, 48]);
    assert_eq!(cfg.is_local, [true, true, false, true, true]);
    assert_eq!(
        (cfg.hidden, cfg.nh_q, cfg.nh_kv, cfg.head_dim, cfg.inter),
        (4608, 48, 8, 128, 18432)
    );
    assert_eq!((cfg.n_spec(), cfg.markov_rank), (7, 256));
}
