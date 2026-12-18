# Operating Trossen Mobile AI

Overview of basic Mobile AI operations: teleoperation, data collection, policy training and inference.

Find more information from the official documentation here: https://docs.trossenrobotics.com/trossen_arm/main/index.html.

## Set Up
Open the terminal (Ctrl+Alt+T) and run the following command:
```bash
cd mobileai-lerobot
source init_env_variables.sh
```
Make sure to run `source init_env_variables.sh` whenever you open a new terminal session. This defines the arms' IP addresses and configuration files, the camera settinsgs, and the Hugging Face user.

## Teleoperation

To teleoperate the system with the cameras, run the following command:

**Note:** If you are new or not confident with controlling the system, set `--robot.max_relative_target` to 5 to limit the robot's sensitivity. Use `null` to unrestrict movement.
```bash
uv run lerobot-teleoperate \
--robot.type=mobileai_robot --robot.id=mobile_follower \
--robot.left_arm_ip_address=$LF_IP --robot.right_arm_ip_address=$RF_IP \
--robot.left_arm_config_file="$LF_CONFIG" --robot.right_arm_config_file="$RF_CONFIG" \
--robot.left_arm_max_relative_target=null --robot.right_arm_max_relative_target=null \
--robot.cameras="$CAMERA_CONFIG" \
--teleop.type=mobileai_leader_teleop --teleop.id=mobile_leader \
--teleop.left_arm_ip_address=$LL_IP --teleop.right_arm_ip_address=$RL_IP \
--teleop.left_arm_config_file="$LL_CONFIG" --teleop.right_arm_config_file="$RL_CONFIG" \
--display_data=true \
--fps=30
```
Run the above code with `--display_data=false` to hide camera and joint angle streams.

* Explain arm startup routine & warning about left wrist roll issue


## Data Collection

To record datasets, you need to first query the huggingface (HF) login information by running the following command: **(UPDATE FOR USING LAUNCH SCRIPT)**
```bash
HF_USER=$(uvx hf auth whoami --format quiet)
echo $HF_USER
```
Ensure the above script prints the the HF username. On the Trossen laptop by default, it should be `mrrl-emcnei`.

Record five episodes and upload your dataset to HF:
```bash
ds_name="<dataset-name>" && \
uv run lerobot-record \
--robot.type=mobileai_robot --robot.id=mobile_follower \
--robot.left_arm_ip_address=$LF_IP --robot.right_arm_ip_address=$RF_IP \
--robot.left_arm_config_file="$LF_CONFIG" --robot.right_arm_config_file="$RF_CONFIG" \
--robot.left_arm_max_relative_target=null --robot.right_arm_max_relative_target=null \
--robot.cameras="$CAMERA_CONFIG" \
--teleop.type=mobileai_leader_teleop --teleop.id=mobile_leader \
--teleop.left_arm_ip_address=$LL_IP --teleop.right_arm_ip_address=$RL_IP \
--teleop.left_arm_config_file="$LL_CONFIG" --teleop.right_arm_config_file="$RL_CONFIG" \
--dataset.root=${HOME}/.cache/huggingface/lerobot/${HF_USER}/${ds_name} \
--dataset.repo_id=${HF_USER}/${ds_name} \
--dataset.episode_time_s=60 \
--dataset.reset_time_s=60 \
--dataset.num_episodes=10 \
--dataset.push_to_hub=true \
--dataset.single_task="Briefly define task (e.g. Pick and place the object)" \
--dataset.num_image_writer_threads_per_camera=8 \
--display_data=true
```
* resume 
* troubleshoot unstable rps with image writer threads
* push to hub for false
* Add relevant tags
* cache storage location. delete if issue

### Visualizing Datasets

#### Online Visualization
Once you record the dataset, you can visualize it online using the HF visualization tool: https://huggingface.co/spaces/lerobot/visualize_dataset.

The dataset ID is formatted as `<hf-username>/<dataset-id>` (e.g. mrrl-emcnei/mobile-test-dataset).

#### Local Visualization
Execute the following script to locally visualize dataset:
```bash
uv run lerobot-dataset-viz \
--repo-id ${HF_USER}/<dataset-id> \
--episode-index 0
```
If you didn’t upload the dataset (i.e., you used `--control.push_to_hub=false`), you can still visualize it locally with:
```bash
uv run lerobot-dataset-viz \
    --repo-id <local_dir_name>/<dataset-id> \
    --mode local \
    --episode-index 0
```
**Note:** The default path for locally stored datasets is `.cache/huggingface/lerobot/`. If you specified a different path during recording, use that path instead.

### Replaying Episodes

Replay the first episode of a specified dataset on your robot:
```bash
uv run lerobot-replay \
--robot.type=mobileai_robot \
--robot.id=mobile_follower \
--robot.left_arm_ip_address=$LF_IP \
--robot.right_arm_ip_address=$RF_IP \
--dataset.repo_id=${HF_USER}/<dataset-id> \
--dataset.episode=0
```

## Policy Training

```bash
uv run lerobot-train \
--dataset.repo_id=${HF_USER}/${ds_name} \
--policy.type=act \
--output_dir=outputs/train/act_pnp-blcb-1p1o \
--job_name=act_pnp-blcb-1p1o \
--policy.device=cuda \
--policy.repo_id=${HF_USER}/act_pnp-blcb-1p1o \
--wandb.enable=false
```
### Training on Unity Cluster

Default sbatch parameters:
```
--job-name=lerobot_train                # Override per run with: sbatch --job-name=...
--partition=gpu                         # Standard non-preemptible GPU queue
--nodes=1                               # Single-node training
--ntasks=1                              # Single Python process
--cpus-per-task=8                       # Match > num_workers (8 CPUs for 6 workers)
--mem=48G                               # Host CPU RAM (not GPU VRAM); tune via `seff`
--time=08:00:00                         # Wall-clock limit (D-HH:MM:SS)
--output=/work/pi_yourpi/%u/logs/%x_%j.out
--error=/work/pi_yourpi/%u/logs/%x_%j.err
--gpus=1                                # Or override with: --gpus=a100:1 / --gpus=l40s:1
--constraint="sm_80&vram40"             # Ampere+ (for cu128) with >=40GB VRAM
```

Default lerobot training parameters in sbatch file:
```bash
--dataset.repo_id="${HF_USER}/${ds_name}"
--output_dir="outputs/train/${pol_name}"
--job_name="${pol_name}"
--policy.device=cuda
--num_workers=6
--wandb.enable=false
--policy.push_to_hub=false
```

Recommended settings for job benchmarking (200 steps) (example dataset: acbag-slidelift-pick):
```bash
export ds_name="acbag-slidelift-pick"
export pol_name="act_${ds_name}_200"
sbatch \
--job-name="${pol_name}" \
--partition=gpu-preempt-highvram \
--qos=short \
--time=00:30:00 \
--gpus=a100:1 \
slurm/train_single.sbatch \
--policy.type=act \
--batch_size=8 \
--steps=200 \
--save_freq=100 \
--log_freq=50
```

For Pi-0:
```bash
sbatch \
--job-name="${pol_name}" \
--partition=gpu-preempt-highvram \
--qos=short \
--time=00:30:00 \
--gpus=a100:1 \
--mem=64G \
slurm/train_single.sbatch \
--policy.type=pi0 \
--policy.pretrained_path=lerobot/pi0_base \
--policy.dtype=bfloat16 \
--policy.gradient_checkpointing=true \
--policy.freeze_vision_encoder=true \
--policy.train_expert_only=false \
--batch_size=32 \
--steps=200 \
--save_freq=100 \
--log_freq=50
```


## Policy Inference
```bash
uv run lerobot-rollout \
--robot.type=mobileai_robot --robot.id=mobile_follower \
--robot.left_arm_ip_address=$LF_IP --robot.right_arm_ip_address=$RF_IP \
--robot.left_arm_config_file="$LF_CONFIG" --robot.right_arm_config_file="$RF_CONFIG" \
--robot.left_arm_max_relative_target=null --robot.right_arm_max_relative_target=null \
--robot.min_time_to_move_multiplier=6.0 \
--robot.cameras="$CAMERA_CONFIG" \
--display_data=true \
--strategy.type=base \
--policy.path=outputs/train/act_default_pnp-cube-1p3o-newlight/checkpoints/last/pretrained_model \
--task="Place the blue cube in the black bowl." \
--interactive=true
```

### Asynchronous Inference

Launch the policy client first:
```bash
uv run python -m lerobot.async_inference.policy_server \
--host=127.0.0.1 \
--port=8080
```

In a separate terminal, launch the robot client:
```bash
uv run python -m lerobot.async_inference.robot_client \
--server_address=127.0.0.1:8080 \
--robot.type=mobileai_robot --robot.id=mobile_follower \
--robot.left_arm_ip_address=$LF_IP --robot.right_arm_ip_address=$RF_IP \
--robot.left_arm_config_file="$LF_CONFIG" --robot.right_arm_config_file="$RF_CONFIG" \
--robot.left_arm_max_relative_target= --robot.right_arm_max_relative_target=0.5 \
--robot.cameras="$CAMERA_CONFIG" \
--task="Place the blue cube in the black bowl." \
--policy_type=act \
--pretrained_name_or_path=outputs/train/act_default_pnp-cube-1p3o-newlight/checkpoints/last/pretrained_model \
--policy_device=cuda \
--actions_per_chunk=50 \
--chunk_size_threshold=0.5 \
--aggregate_fn_name=weighted_average \
--debug_visualize_queue_size=true
```