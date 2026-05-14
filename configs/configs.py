from data.data_loader import DataConfig
from pi05_model.config import Pi0Config
from finetune_new import TrainConfig
from data.data_loader import RepackTransform

ALLCONFIGS = {
    "test_run":{
        "data_config": DataConfig(
            repo_id = None,
            local_root = "/media/sunhao/T71/svla_so101_pickplace",
            asset_id = "svla_so101_pickplace_norm_stats+action_horizon_10",
            norm_stats_dir = "/media/sunhao/T71/Assets/svla_so101_pickplace_norm_stats+action_horizon_10",
            use_quantile_norm = True,
            repack_transforms=(
                RepackTransform({
                    "images": {
                        "base_0_rgb":       "observation.images.up",
                        "left_wrist_0_rgb": "observation.images.side",
                        "right_wrist_0_rgb": "observation.images.side", # Note: LeRobot's dataset only has one wrist camera, so we use the same image for both left and right wrists.
                    },
                    "state":      "observation.state",
                    "actions":    "action",
                    "task_index": "task_index",
                }),
            ),
            data_transforms=(),
            action_sequence_keys=("action",),         # LeRobot uses "action" here, not "actions"
            prompt_from_task=True,                   # raw sample already carries `prompt`
            default_prompt=None,
            tokenizer_path="/media/sunhao/T71/Pi0.5/paligemma_tokenizer/paligemma_tokenizer.model",
        ),
        "model_config": Pi0Config(pi05=True),
        "train_config": TrainConfig(
            project_name="pi",
            exp_name="test_run",
            run_dir="./runs",
            log_interval=10, # in steps
            save_interval=1000, # in steps
            resume=False, # If true, will resume training from load_checkpoint_dir.
            load_checkpoint_dir=None,  # If resuming, the directory to load checkpoints from
            wandb_enabled=True, # If true, will enable wandb logging.
            
            model_config=None,
            pytorch_weight_path="/media/sunhao/T71/Pi0.5/pi05_base_torch", # Optional path to a PyTorch checkpoint to load weights from, for finetuning
            freeze_stage="vlm",

            # Training hyperparameters.
            pytorch_training_precision="bfloat16", # Precision for PyTorch training.
            # The parameters below should be tuned based on tasks.
            # Refer to Pi0.5/OriginalCodes/openpi/src/openpi/training/config.py for some detailed examples
            warmup_steps=1_000,
            peak_lr=2.5e-5,
            decay_steps=30_000,
            end_lr=2.5e-6,
            optimizer_b1=0.9,
            optimizer_b2=0.95,
            optimizer_eps=1e-8,
            optimizer_weight_decay=1e-10,
            optimizer_clip_gradient_norm=1.0,
            num_train_steps=30_000,

            # Data configuration.
            seed=42,
            batch_size=16*3, # Global batch size. Not per-GPU — the actual batch size per GPU will be calculated as `batch_size // GPUs`.
            num_workers=2,
            zero_grad_double_check=True,  # If true, will check that gradients are actually zeroed after optim.zero_grad() and log a warning if not.
            data_config=None,
        ),
    }
}