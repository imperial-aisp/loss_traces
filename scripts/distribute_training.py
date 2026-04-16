import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from queue import Queue, Empty

MODEL_DIR = '/home/euodia/rds/home/trained_models'

class ExperimentRunner:
    def __init__(self, servers, base_args, method_args, max_tasks_per_server=4, progress_file="/home/euodia/experiment_progress_shadow.json"):
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

        self.servers = servers
        self.base_args = base_args
        self.method_args = method_args
        self.progress_file = progress_file
        self.max_retries = 5
        self.retry_delay = 60  # seconds
        self.connection_timeout = 30  # seconds
        
        # Handle max_tasks_per_server as either a single value or a dict
        if isinstance(max_tasks_per_server, dict):
            self.max_tasks_per_server = max_tasks_per_server
        else:
            # If a single value is provided, apply it to all servers
            self.max_tasks_per_server = {server: max_tasks_per_server for server in servers.values()}
            
        self.reconnect_backoff = [60, 120, 300, 600]  # Progressive backoff delays in seconds

        # Task management
        self.task_queue = Queue()
        self.active_tasks = set()  # Track currently running tasks
        self.completed_tasks = self._load_progress()
        self.task_progress = {}  # Track progress of individual shadow models

        # GPU management - create a pool of GPUs (2 per server)
        self.gpu_pool = {}
        for server_name, server_addr in servers.items():
            if self.max_tasks_per_server.get(server_addr, 0) > 0:
                if server_name not in ["pheonix"]:  # Only add servers that can run tasks
                    self.gpu_pool[f"{server_addr}:0"] = {"server": server_addr, "gpu_id": 0, "in_use": False}
                if server_name not in ["pheonix"]:
                    self.gpu_pool[f"{server_addr}:1"] = {"server": server_addr, "gpu_id": 1, "in_use": False}

                if server_name in ["pheonix"]:
                    for i in range(4):
                        self.gpu_pool[f"{server_addr}:{i}"] = {"server": server_addr, "gpu_id": 0, "in_use": False}
        
        self.gpu_lock = threading.Lock()

        # Server management
        self.server_status = {
            server: {
                "available": True,
                "running_tasks": 0,
                "last_error": None,
                "consecutive_failures": 0,
                "last_connection_attempt": 0
            } for server in servers.values()
        }
        self.server_lock = threading.Lock()

        # Shutdown flag for graceful termination
        self.shutdown_flag = threading.Event()

        # Precompile GPU flag pattern for reuse across methods
        self.gpu_pattern = re.compile(r'\s*--gpu\s*:[0-9]+')

    def _load_progress(self):
        """Load previously completed tasks and shadow model progress from progress file."""
        try:
            if os.path.exists(self.progress_file):
                with open(self.progress_file, 'r') as f:
                    data = json.load(f)
                    print(data)
                    if isinstance(data, list):
                        # Handle old format
                        return set(data)
                    else:
                        # New format with shadow model progress tracking
                        self.task_progress = data.get('progress', {})
                        return set(data.get('completed', []))
        except (json.JSONDecodeError, IOError) as e:
            self.logger.error(f"Error loading progress file: {e}")
            if os.path.exists(self.progress_file):
                backup_file = f"{self.progress_file}.backup.{int(time.time())}"
                os.rename(self.progress_file, backup_file)
                self.logger.info(f"Backed up corrupted progress file to {backup_file}")
        return set()

    def _save_progress(self):
        """Save completed tasks and shadow model progress to progress file."""
        try:
            data = {
                'completed': list(self.completed_tasks),
                'progress': self.task_progress
            }
            with open(self.progress_file, 'w') as f:
                json.dump(data, f)
        except IOError as e:
            self.logger.error(f"Error saving progress file: {e}")

    def get_available_gpu(self):
        """Get an available GPU from the pool."""
        with self.gpu_lock:
            available_gpus = [
                (gpu_id, info) for gpu_id, info in self.gpu_pool.items()
                if not info["in_use"] and 
                self.server_status[info["server"]]["available"] and
                self.server_status[info["server"]]["running_tasks"] < self.max_tasks_per_server.get(info["server"], 4)
            ]
            
            if not available_gpus:
                return None, None
            
            # Select a GPU
            gpu_id, info = available_gpus[0]  # Take the first available GPU
            
            # Mark GPU as in use
            info["in_use"] = True
            
            # Update server status
            server = info["server"]
            with self.server_lock:
                self.server_status[server]["running_tasks"] += 1
                if self.server_status[server]["running_tasks"] >= self.max_tasks_per_server.get(server, 4):
                    self.server_status[server]["available"] = False
            
            self.logger.info(f"Allocated GPU {gpu_id} on server {server} (running tasks: {self.server_status[server]['running_tasks']})")
            return gpu_id, info

    def release_gpu(self, gpu_id, task_succeeded=True):
        """Release a GPU back to the pool."""
        with self.gpu_lock:
            if gpu_id not in self.gpu_pool:
                self.logger.warning(f"Attempted to release unknown GPU: {gpu_id}")
                return
                
            info = self.gpu_pool[gpu_id]
            info["in_use"] = False
            
            # Update server status
            server = info["server"]
            with self.server_lock:
                self.server_status[server]["running_tasks"] = max(0, self.server_status[server]["running_tasks"] - 1)
                self.server_status[server]["available"] = True
            
            self.logger.info(f"Released GPU {gpu_id} on server {server} (running tasks: {self.server_status[server]['running_tasks']})")

    def check_shadow_status(self, exp_id):
        shadow_idx = 0
        model_dir = os.path.join(MODEL_DIR, exp_id)
        while True:
            model_path = Path(model_dir) / f'shadow_{shadow_idx}'
            if not model_path.is_file():
                break
            shadow_idx +=1
        return shadow_idx

    def run_training_on_gpu(self, gpu_id, command):
        """Run the training script on a specific GPU."""
        gpu_info = self.gpu_pool[gpu_id]
        server = gpu_info["server"]
        gpu_num = gpu_info["gpu_id"]
        
        # Replace any GPU specification in the command with our allocated GPU
        command = re.sub(r'--gpu\s+:[0-9]+', f'--gpu :{gpu_num}', command)
        if '--gpu' not in command:
            command += f' --gpu :{gpu_num}'
            
        stripped_command = self._strip_gpu(command)
        task_id = f"{gpu_id}:{stripped_command}"

        # Skip if this command (ignoring GPU assignment) has already completed
        completed_core_cmds = {self._strip_gpu(t.split(':', 1)[-1]) for t in self.completed_tasks}
        if stripped_command in completed_core_cmds:
            self.logger.info(f"Skipping completed task: {task_id}")
            self.release_gpu(gpu_id)
            return True

        print("COMPLETED TASKS:", len(self.completed_tasks))
        if task_id in self.completed_tasks:
            self.logger.info(f"Skipping completed task: {task_id}")
            self.release_gpu(gpu_id)
            return True

        if task_id in self.active_tasks:
            self.logger.warning(f"Task {task_id} is already running, skipping")
            self.release_gpu(gpu_id)
            return False

        self.active_tasks.add(task_id)

        full_command = f'cd /data/euodia && source /data/euodia/venv2/bin/activate && python3 {command}'

        try:
            self.logger.info(f"Starting task on GPU {gpu_id} (server {server}, GPU {gpu_num}): {command}")
            process = subprocess.Popen(
                ["ssh", server, full_command],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                universal_newlines=True
            )

            while True:
                # Read output line by line
                if process.stdout is None:
                    break
                    
                output = process.stdout.readline()
                if output:
                    sys.stdout.write(output)
                    sys.stdout.flush()
                    if ("Finished training" in output):
                        self.completed_tasks.add(task_id)
                        self._save_progress()
                        self.release_gpu(gpu_id, True)
                        self.logger.info(f"Successfully completed task {task_id}")
                        break
                
                # Check if process has ended
                return_code = process.poll()
                if return_code is not None:
                    # Process has ended
                    if return_code != 0:
                        self.logger.error(f"Task failed on GPU {gpu_id} with return code {return_code}: {task_id}")
                        stderr = ""
                        if process.stderr is not None:
                            stderr = process.stderr.read()
                        sys.stderr.write(output)
                        self.logger.error(f"stderr: {stderr}")
                        self.release_gpu(gpu_id, False)
                        return False
                    break

                time.sleep(0.1)

            # Clean up
            if process.stdout is not None:
                process.stdout.close()
            if process.stderr is not None:
                process.stderr.close()
            return True

        except subprocess.TimeoutExpired:
            self.logger.error(f"Task {task_id} timed out on GPU {gpu_id}")
            self.release_gpu(gpu_id, False)
            return False
        except Exception as e:
            self.logger.error(f"Unexpected error running task {task_id} on GPU {gpu_id}: {str(e)}")
            self.release_gpu(gpu_id, False)
            return False
        finally:
            self.active_tasks.remove(task_id)

    def _strip_gpu(self, command: str) -> str:
        """
        Remove GPU specification (e.g. '--gpu :0') from a command string so that
        commands can be compared regardless of the GPU they were executed on.
        """
        return self.gpu_pattern.sub('', command).strip()

    def worker(self):
        """Worker function that allocates tasks to available GPUs."""
        while not self.shutdown_flag.is_set():
            try:
                gpu_id, gpu_info = self.get_available_gpu()
                if not gpu_id:
                    print("No available GPUs, trying again")
                    time.sleep(5)
                    continue
                
                try:
                    command = self.task_queue.get_nowait()
                except Empty:
                    self.release_gpu(gpu_id)
                    break

                success = self.run_training_on_gpu(gpu_id, command)
                if not success:
                    self.task_queue.put(command)
                self.task_queue.task_done()

            except Exception as e:
                self.logger.error(f"Worker error: {str(e)}")
                continue

    def distribute_tasks(self, taskset):
        """Distribute tasks with improved monitoring and error handling."""
        # Initialize the task queue
        for task in taskset:
            self.task_queue.put(task)

        total_tasks = self.task_queue.qsize()
        self.logger.info(f"Starting distribution of {total_tasks} tasks")

        # Create workers - one per GPU in the pool
        workers = []
        for _ in range(len(self.gpu_pool)):
            thread = threading.Thread(target=self.worker)
            thread.daemon = True  # Allow program to exit if these threads are still running
            thread.start()
            workers.append(thread)

        try:
            # Wait for all tasks to complete or shutdown flag to be set
            while not self.shutdown_flag.is_set():
                completed = len(self.completed_tasks)
                remaining = self.task_queue.qsize()
                self.logger.info(f"Progress: {completed}/{total_tasks} completed, {remaining} remaining")

                if self.task_queue.empty() and len(self.active_tasks) == 0:
                    break

                time.sleep(10)

        except KeyboardInterrupt:
            self.logger.info("Received shutdown signal, waiting for current tasks to complete...")
            self.shutdown_flag.set()

        # Wait for all workers to finish
        for worker in workers:
            worker.join(timeout=1)

        self.logger.info(
            f"Task distribution completed. {len(self.completed_tasks)}/{total_tasks} tasks finished successfully")

    def generate_taskset(self):
        """
        Generate the taskset based on the base arguments and method arguments.
        """
        taskset = []
        for arch in self.base_args['models']:
            # Check if we're generating shadow model tasks
            is_shadow_mode = "shadow" in self.base_args['base_args_template']
            
            # Get model-specific parameters if available, otherwise use defaults
            model_params = self.base_args.get('model_specific_args', {}).get(arch, {})
            
            # Base configuration for this architecture
            base_args = self.base_args['base_args_template'].format(
                remote_path=self.base_args['remote_path'],
                gpu=self.base_args['gpu'],
                dataset=model_params.get('dataset', self.base_args['dataset']),
                seed=model_params.get('seed', self.base_args['seed']),
                batchsize=model_params.get('bs', self.base_args['bs']),
                lr=model_params.get('lr', self.base_args['lr']),
                epochs=model_params.get('epochs', self.base_args['epochs']),
                model_start=model_params.get('model_start', self.base_args['model_start']),
                shadow_count=model_params.get('shadow_count', self.base_args['shadow_count']),
                weight_decay=model_params.get('weight_decay', self.base_args['weight_decay']),
                momentum=model_params.get('momentum', self.base_args['momentum']),
                arch=arch
            )
            
            # For target models
            if not is_shadow_mode:
                exp_id = f"{arch}_new"
                taskset.append(base_args + f" --exp_id {exp_id}")
                
                # Add method variants for target models
                for key, exp in self.method_args.items():
                    exp_id = f"{arch}_{key}"
                    if key == "clip_norm":
                        exp_id = exp_id + f"_{model_params.get('clip_norm', self.base_args['clip_norm'])}"
                    elif key == "weight_decay":
                        exp_id = exp_id + f"_{model_params.get('weight_decay', self.base_args['weight_decay'])}"
                    # taskset.append(base_args + exp + f" --exp_id {exp_id}")
                    taskset.append(base_args + f" --exp_id {exp_id}")
            
            # For shadow models - create individual tasks for each shadow model
            else:
                # Default shadow models
                exp_id = f"{arch}_new"
                # shadow_start = self.check_shadow_status(exp_id)
                shadow_start = model_params.get('model_start', self.base_args['model_start'])
                shadow_count = model_params.get('shadow_count', self.base_args['shadow_count'])
                
                # Create individual tasks for each shadow model
                for shadow_idx in range(shadow_start, shadow_count):
                    shadow_args = base_args.replace(
                        f"--model_start {shadow_start} --model_stop {shadow_count}",
                        f"--model_start {shadow_idx} --model_stop {shadow_idx+1}"
                    )
                    # taskset.append(shadow_args + f" --exp_id {exp_id}")
                
                # Add method variants for shadow models
                for key, exp in self.method_args.items():
                    exp_id = f"{arch}_{key}"
                    if key == "clip_norm":
                        exp_id = exp_id + f"_{model_params.get('clip_norm', self.base_args['clip_norm'])}"
                    elif key == "weight_decay":
                        exp_id = exp_id + f"_{model_params.get('weight_decay', self.base_args['weight_decay'])}"

                    shadow_start = model_params.get('model_start', self.base_args['model_start'])
                    shadow_count = model_params.get('shadow_count', self.base_args['shadow_count'])
                    
                    # Create individual tasks for each shadow model with this method
                    for shadow_idx in range(shadow_start, shadow_count):
                        shadow_args = base_args.replace(
                            f"--model_start {shadow_start} --model_stop {shadow_count}",
                            f"--model_start {shadow_idx} --model_stop {shadow_idx+1}"
                        )
                        taskset.append(shadow_args + exp + f" --exp_id {exp_id}")
                        
        return taskset

if __name__ == "__main__":
    servers = {
        "pheonix": "euodia@146-169-11-215.dsi.ic.ac.uk",
        "dab": "euodia@146-169-8-100.dsi.ic.ac.uk",
        "cozonac": "euodia@146-169-8-113.dsi.ic.ac.uk",
        "dab": "euodia@146-169-8-100.dsi.ic.ac.uk",
        "ciorba": "euodia@146-169-8-97.dsi.ic.ac.uk",
        "moretti": "euodia@146-169-11-72.dsi.ic.ac.uk",
        "tofu": "euodia@146-169-11-214.dsi.ic.ac.uk",   
        "asahi": "euodia@146-169-11-223.dsi.ic.ac.uk",
    }

    modes = {
        "target": "{remote_path}/main.py --arch {arch} --track_computed_loss --augment --weight_decay {weight_decay} --momentum {momentum} --gpu {gpu} --dataset {dataset} --seed {seed} --batchsize {batchsize} --lr {lr} --epochs {epochs} --checkpoint",
        "shadows": "{remote_path}/main.py --arch {arch} --track_computed_loss --augment --weight_decay {weight_decay} --momentum {momentum} --gpu {gpu} --dataset {dataset} --seed {seed} --batchsize {batchsize} --lr {lr} --epochs {epochs} --checkpoint --model_start {model_start} --model_stop {shadow_count} --shadow_count {shadow_count}",
        ##TODO: Replace with new attack script
        "attack": "{remote_path}/attacks.py --arch {arch} --gpu {gpu} --attack LiRA --dataset {dataset}"
    }

    base_args = {
        # "norm_tracker_path": "/home/euodia/loss_traces",
        "remote_path": "/data/euodia/loss_traces",
        "cpus": "19-20",
        "gpu": ":0",
        "dataset": "CIFAR10",
        "epochs": 200,
        "lr": 0.1,
        "bs": 256,
        "dual_count": 1,
        "seed": 34568,
        "weight_decay": 5e-4,
        "momentum": 0.9,
        "clip_norm": 0.75,
        "shadow_count": 64,
        "model_start": 0,
        "models": 
        # ["wrn28-2", "wrn40-4", "wrn28-10",]
                   [ "rn-18", "rn-20", "densenet121", "mobilenetv2", "vgg16"],
        "base_args_template": modes["target"],
        # Model-specific parameter overrides
        "model_specific_args": {
            "wrn28-2": {
                "lr": 0.1,
                "epochs": 100,
                # "weight_decay": 0
            },
            "vgg16": {
                "lr": 0.001,
                # "epochs": 200
            },
            "rn-18": {
                "lr": 0.1,
                # "bs": 64,
                "epochs": 200
            },
            "rn-20": {
                "lr": 0.1,
                # "bs": 64,
                "weight_decay": 0,
                "epochs": 200
            },
            "densenet121": {
                "lr": 0.1,
                # "bs": 64,
                "epochs": 100
            },
            "mobilenetv2": {
                "lr": 0.001,
                "epochs": 100
            }
        }
    }

    method_args = {
        # "weight_decay": f" --weight_decay {base_args['weight_decay']}",
        ##TODO: Train when possible
        # "private": " --private",
        # "clip_norm": f" --clip_norm {base_args['clip_norm']}",
        # "augment": " --augment"
    }

    # Define server-specific task limits
    server_task_limits = {
        "euodia@146-169-11-223.dsi.ic.ac.uk": 2,  # asahi
        "euodia@146-169-8-97.dsi.ic.ac.uk": 2,    # ciorba
        "euodia@146-169-11-214.dsi.ic.ac.uk": 2,   # tofu
        "euodia@146-169-11-72.dsi.ic.ac.uk": 2,   # moretti
        "euodia@146-169-8-113.dsi.ic.ac.uk": 2,   # cozonac
        "euodia@146-169-8-100.dsi.ic.ac.uk": 2,   # dab
        "euodia@146-169-11-215.dsi.ic.ac.uk": 2,   # pheonix
    }

    # Example of how to use the dynamic task system
    # runner = ExperimentRunner(servers, base_args, method_args, max_tasks_per_server=server_task_limits, progress_file="/home/euodia/targets.json")
    # initial_taskset = runner.generate_taskset()

    # runner.distribute_tasks(initial_taskset)

    # Train shadow models
    # base_args["base_args_template"] = modes["shadows"]
    # runner = ExperimentRunner(servers, base_args, method_args, max_tasks_per_server=server_task_limits, progress_file="/home/euodia/experiment_dp_0.1.json")
    # shadow_taskset = runner.generate_taskset()


    # Task set for CIFAR100 models based on hyperparameter table
    cifar100_tasks = [
        # wrn28-2
        # f"/data/euodia/loss_traces/main.py --track_computed_loss --arch wrn28-2 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id wrn28-2_mdlvl_CIFAR100_step_no_ffcv",
        
        # # wrn28-10
        f"/data/euodia/loss_traces/main.py --track_computed_loss --arch wrn28-10 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 100 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id wrn28-10_mdlvl_CIFAR100_step_no_ffcv",
        
        # # wrn40-4
        f"/data/euodia/loss_traces/main.py --track_computed_loss --arch wrn40-4 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 100 --checkpoint --augment --weight_decay 1e-4 --momentum 0.9 --scheduler cosine --exp_id wrn40-4_mdlvl_CIFAR100_step_no_ffcv",
        
        # # rn-20
        # f"/data/euodia/loss_traces/main.py --track_computed_loss --arch rn-20 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00001 --momentum 0.9 --scheduler cosine --exp_id rn-20_mdlvl_CIFAR100_step_no_ffcv",
        
        # # rn-18
        # f"/data/euodia/loss_traces/main.py --track_computed_loss --arch rn-18 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.0005 --momentum 0.9 --scheduler cosine --exp_id rn-18_mdlvl_CIFAR100_step_no_ffcv",
        
        # # densenet121
        # f"/data/euodia/loss_traces/main.py --track_computed_loss --arch densenet121 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id densenet121_mdlvl_CIFAR100_step_no_ffcv",
        
        # mobilenetv2
        # f"/data/euodia/loss_traces/main.py --track_computed_loss --arch mobilenetv2 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id mobilenetv2_mdlvl_CIFAR100_step_no_ffcv",
        
        # # vgg16
        # f"/data/euodia/loss_traces/main.py --track_computed_loss --arch vgg16 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.01 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id vgg16_mdlvl_CIFAR100_step_no_ffcv",
        
        # # vgg11
        # f"/data/euodia/loss_traces/main.py --track_computed_loss --arch vgg11 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.01 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id vgg11_mdlvl_CIFAR100_step_no_ffcv"
    ]
    # Task set for MNIST models based on hyperparameter table
    mnist_tasks = [
        # wrn28-2
        f"/data/euodia/loss_traces/main.py --track_computed_loss --arch wrn28-2 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.10 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id wrn28-2_mdlvl_MNIST_step_no_ffcv",
        
        # wrn28-10
        f"/data/euodia/loss_traces/main.py --track_computed_loss --arch wrn28-10 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.10 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id wrn28-10_mdlvl_MNIST_step_no_ffcv",
        
        # wrn40-4
        f"/data/euodia/loss_traces/main.py --track_computed_loss --arch wrn40-4 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.10 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id wrn40-4_mdlvl_MNIST_step_no_ffcv",
        
        # rn-20
        f"/data/euodia/loss_traces/main.py --track_computed_loss --arch rn-20 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.10 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id rn-20_mdlvl_MNIST_step_no_ffcv",
        
        # rn-18
        f"/data/euodia/loss_traces/main.py --track_computed_loss --arch rn-18 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.10 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id rn-18_mdlvl_MNIST_step_no_ffcv",
        
        # densenet121
        f"/data/euodia/loss_traces/main.py --track_computed_loss --arch densenet121 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.10 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id densenet121_mdlvl_MNIST_step_no_ffcv",
        
        # mobilenetv2
        f"/data/euodia/loss_traces/main.py --track_computed_loss --arch mobilenetv2 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.10 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id mobilenetv2_mdlvl_MNIST_step_no_ffcv",
        
        # vgg16
        f"/data/euodia/loss_traces/main.py --track_computed_loss --arch vgg16 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.01 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id vgg16_mdlvl_MNIST_step_no_ffcv",
        
        # vgg11
        f"/data/euodia/loss_traces/main.py --track_computed_loss --arch vgg11 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.01 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id vgg11_mdlvl_MNIST_step_no_ffcv"
    ]
    
    # MNIST shadow models
    mnist_shadow_tasks = [
        # wrn28-2
        [f"/data/euodia/loss_traces/main.py --arch wrn28-2 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.10 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id wrn28-2_mdlvl_MNIST_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # wrn28-10
        [f"/data/euodia/loss_traces/main.py --arch wrn28-10 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.10 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id wrn28-10_mdlvl_MNIST_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # wrn40-4
        [f"/data/euodia/loss_traces/main.py --arch wrn40-4 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.10 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id wrn40-4_mdlvl_MNIST_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # rn-20
        [f"/data/euodia/loss_traces/main.py --arch rn-20 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.10 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id rn-20_mdlvl_MNIST_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # rn-18
        [f"/data/euodia/loss_traces/main.py --arch rn-18 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.10 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id rn-18_mdlvl_MNIST_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # densenet121
        [f"/data/euodia/loss_traces/main.py --arch densenet121 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.10 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id densenet121_mdlvl_MNIST_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # mobilenetv2
        [f"/data/euodia/loss_traces/main.py --arch mobilenetv2 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.10 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id mobilenetv2_mdlvl_MNIST_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # vgg16
        [f"/data/euodia/loss_traces/main.py --arch vgg16 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.01 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id vgg16_mdlvl_MNIST_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # vgg11
        [f"/data/euodia/loss_traces/main.py --arch vgg11 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.01 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id vgg11_mdlvl_MNIST_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
    ]

    # cifar10 shadow models
    cifar10_shadow_tasks = [
        # # wrn28-2
        # [f"/data/euodia/loss_traces/main.py --arch wrn28-2 --gpu :0 --dataset CIFAR10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id wrn28-2_mdlvl_CIFAR10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # # wrn28-10
        # [f"/data/euodia/loss_traces/main.py --arch wrn28-10 --gpu :0 --dataset CIFAR10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 100 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id wrn28-10_mdlvl_CIFAR10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # # wrn40-4
        # [f"/data/euodia/loss_traces/main.py --arch wrn40-4 --gpu :0 --dataset CIFAR10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 100 --checkpoint --augment --weight_decay 1e-4 --momentum 0.9 --scheduler cosine --exp_id wrn40-4_mdlvl_CIFAR10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # rn-20
        # [f"/data/euodia/loss_traces/main.py --arch rn-20 --gpu :0 --dataset CIFAR10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00001 --momentum 0.9 --scheduler cosine --exp_id rn-20_mdlvl_CIFAR10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # # rn-18
        # [f"/data/euodia/loss_traces/main.py --arch rn-18 --gpu :0 --dataset CIFAR10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00001 --momentum 0.9 --scheduler cosine --exp_id rn-18_mdlvl_CIFAR10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # densenet121
        # [f"/data/euodia/loss_traces/main.py --arch densenet121 --gpu :0 --dataset CIFAR10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id densenet121_mdlvl_CIFAR10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # mobilenetv2
        # [f"/data/euodia/loss_traces/main.py --arch mobilenetv2 --gpu :0 --dataset CIFAR10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id mobilenetv2_mdlvl_CIFAR10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # vgg16
        [f"/data/euodia/loss_traces/main.py --arch vgg16 --gpu :0 --dataset CIFAR10 --seed 2546 --batchsize 256 --lr 0.01 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id vgg16_mdlvl_CIFAR10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in [1,3,5,14]],
        
        # # vgg11
        # [f"/data/euodia/loss_traces/main.py --arch vgg11 --gpu :0 --dataset CIFAR10 --seed 2546 --batchsize 256 --lr 0.01 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id vgg11_mdlvl_CIFAR10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
    ]
    mnist_shadow_tasks = [item for sublist in mnist_shadow_tasks for item in sublist]
    # CIFAR100 shadow models
    cifar100_shadow_tasks =[
        # wrn28-2
        # [f"/data/euodia/loss_traces/main.py --arch wrn28-2 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id wrn28-2_mdlvl_CIFAR100_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # # wrn28-10
        [f"/data/euodia/loss_traces/main.py --arch wrn28-10 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 100 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id wrn28-10_mdlvl_CIFAR100_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # # wrn40-4
        [f"/data/euodia/loss_traces/main.py --arch wrn40-4 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 100 --checkpoint --augment --weight_decay 1e-4 --momentum 0.9 --scheduler cosine --exp_id wrn40-4_mdlvl_CIFAR100_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # # rn-20
        # [f"/data/euodia/loss_traces/main.py --arch rn-20 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00001 --momentum 0.9 --scheduler cosine --exp_id rn-20_mdlvl_CIFAR100_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # rn-18
        # [f"/data/euodia/loss_traces/main.py --arch rn-18 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.0005 --momentum 0.9 --scheduler cosine --exp_id rn-18_mdlvl_CIFAR100_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in [5,6,11,12,26,27]],
        
        # # densenet121
        # [f"/data/euodia/loss_traces/main.py --arch densenet121 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id densenet121_mdlvl_CIFAR100_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # # mobilenetv2
        # [f"/data/euodia/loss_traces/main.py --arch mobilenetv2 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id mobilenetv2_mdlvl_CIFAR100_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # vgg16
        # [f"/data/euodia/loss_traces/main.py --arch vgg16 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.01 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id vgg16_mdlvl_CIFAR100_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # # vgg11s
        # [f"/data/euodia/loss_traces/main.py --arch vgg11 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.01 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id vgg11_mdlvl_CIFAR100_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
    ]
    cinic10_shadow_tasks =[
        # wrn28-2
        [f"/data/euodia/loss_traces/main.py --arch wrn28-2 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id wrn28-2_mdlvl_CINIC10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in [0, 8, 16, 17, 18, 19, 20, 21, 22, 23, 24, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 48, 49, 56, 57]],
        
        # # wrn28-10
        # [f"/data/euodia/loss_traces/main.py --arch wrn28-10 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 100 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id wrn28-10_mdlvl_CINIC10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # # wrn40-4
        # [f"/data/euodia/loss_traces/main.py --arch wrn40-4 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 100 --checkpoint --augment --weight_decay 1e-4 --momentum 0.9 --scheduler cosine --exp_id wrn40-4_mdlvl_CINIC10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # rn-20
        [f"/data/euodia/loss_traces/main.py --arch rn-20 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00001 --momentum 0.9 --scheduler cosine --exp_id rn-20_mdlvl_CINIC10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in [5, 6, 9, 10, 11, 12, 15, 16, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 34, 35, 38, 39, 44, 45, 48, 49, 52, 53, 56, 57, 58, 59, 60, 61, 62, 63]],
        
        #rn-18
        [f"/data/euodia/loss_traces/main.py --arch rn-18 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.0005 --momentum 0.9 --scheduler cosine --exp_id rn-18_mdlvl_CINIC10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 25, 26]],
        
        # densenet121
        # [f"/data/euodia/loss_traces/main.py --arch densenet121 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id densenet121_mdlvl_CINIC10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
        
        # mobilenetv2
        [f"/data/euodia/loss_traces/main.py --arch mobilenetv2 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id mobilenetv2_mdlvl_CINIC10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in [1]],
        
        #vgg16
        [f"/data/euodia/loss_traces/main.py --arch vgg16 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.01 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id vgg16_mdlvl_CINIC10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in [0]],
        
        # vgg11
        [f"/data/euodia/loss_traces/main.py --arch vgg11 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.01 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id vgg11_mdlvl_CINIC10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in [16,17]],
    ]

    # cifar100_shadow_tasks = [item for sublist in cifar100_shadow_tasks for item in sublist]
    # # mnist_shadow_tasks = [item for sublist in mnist_shadow_tasks for item in sublist]
    # cifar10_shadow_tasks = [item for sublist in cifar10_shadow_tasks for item in sublist]

    # attack_tasks = [
    #     f"/data/euodia/loss_traces/attacks.py --arch {arch} --attack RMIA --gpu :0 --dataset {dataset} --exp_id {arch}_mdlvl_{dataset}_step_no_ffcv" for arch in ["wrn28-2", "wrn28-10", "wrn40-4", "rn-20", "rn-18", "densenet121", "mobilenetv2", "vgg16", "vgg11"] for dataset in ["CIFAR10", "CIFAR100", "MNIST", "CINIC10"]
    # ]
    
    
    # fix = [[f"/data/euodia/loss_traces/main.py --arch vgg16 --gpu :0 --dataset MNIST --seed 2546 --batchsize 256 --lr 0.01 --epochs 50 --checkpoint --augment --weight_decay 5e-4 --momentum 0.9 --scheduler cosine --exp_id vgg16_mdlvl_MNIST_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in [4,6,23,33,34,60,61,63]],
    
    # ]

    # fix = [item for sublist in fix fosr item in sublist]
    # runner.progress_file = "/home/euodia/experiment_progress_shadow_fix.json"

    dp_tasks = []
    dp_shadow_tasks = []
    noise_multipliers = [0.2]
    clip_norms = [20, 50]
    
    # for noise in noise_multipliers:
    #     for clip in clip_norms:
    #         dp_tasks.extend([
    #             [f"/data/euodia/loss_traces/main.py --track_computed_loss --arch wrn28-2 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id wrn28-2_mdlvl_CIFAR100_step_no_ffcv_dp_noise_{noise}_clip_{clip} --noise_multiplier {noise} --clip_norm {clip}"],
    #             [f"/data/euodia/loss_traces/main.py --track_computed_loss --arch densenet121 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id densenet121_mdlvl_CIFAR100_step_no_ffcv_dp_noise_{noise}_clip_{clip} --noise_multiplier {noise} --clip_norm {clip}"],
    #             [f"/data/euodia/loss_traces/main.py --track_computed_loss --arch rn-18 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.01 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id rn-18_mdlvl_CIFAR100_step_no_ffcv_dp_noise_{noise}_clip_{clip} --noise_multiplier {noise} --clip_norm {clip}"]
    #         ])
    # dp_tasks = [item for sublist in dp_tasks for item in sublist]

    # for noise in noise_multipliers:
    #     for clip in clip_norms:
    #         dp_shadow_tasks.extend([
    #             [f"/data/euodia/loss_traces/main.py --arch wrn28-2 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id wrn28-2_mdlvl_CIFAR100_step_no_ffcv_dp_noise_{noise}_clip_{clip} --noise_multiplier {noise} --clip_norm {clip} --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
    #             [f"/data/euodia/loss_traces/main.py --arch densenet121 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id densenet121_mdlvl_CIFAR100_step_no_ffcv_dp_noise_{noise}_clip_{clip} --noise_multiplier {noise} --clip_norm {clip} --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)],
    #             [f"/data/euodia/loss_traces/main.py --arch rn-18 --gpu :0 --dataset CIFAR100 --seed 2546 --batchsize 256 --lr 0.01 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id rn-18_mdlvl_CIFAR100_step_no_ffcv_dp_noise_{noise}_clip_{clip} --noise_multiplier {noise} --clip_norm {clip} --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(64)]
    #         ])

    # dp_shadow_tasks = [item for sublist in dp_shadow_tasks for item in sublist]

    # dp_attack_tasks = []
    # for noise in noise_multipliers:
    #     for clip in clip_norms:
    #         dp_attack_tasks.extend([
    #             [f"/data/euodia/loss_traces/attacks.py --arch wrn28-2 --gpu :0 --dataset CIFAR100 --attack LiRA --compute_intermediate --exp_id wrn28-2_mdlvl_CIFAR100_step_no_ffcv_dp_noise_{noise}_clip_{clip}"],
    #             [f"/data/euodia/loss_traces/attacks.py --arch densenet121 --gpu :0 --dataset CIFAR100 --attack LiRA --compute_intermediate --exp_id densenet121_mdlvl_CIFAR100_step_no_ffcv_dp_noise_{noise}_clip_{clip}"],
    #             [f"/data/euodia/loss_traces/attacks.py --arch rn-18 --gpu :0 --dataset CIFAR100 --attack LiRA --compute_intermediate --exp_id rn-18_mdlvl_CIFAR100_step_no_ffcv_dp_noise_{noise}_clip_{clip}"]
    #         ])

    
    # dp_attack_tasks = [item for sublist in dp_attack_tasks for item in sublist]

    

    base_attack_tasks = []
    archs = ["wrn28-2", "wrn28-10", "wrn40-4", "rn-20", "rn-18", "densenet121", "mobilenetv2", "vgg16", "vgg11"]
    datasets = ["CIFAR100", "CIFAR10", "CINIC10", "MNIST"]
    # checkpoints = range(10, 100, 10)
    for arch in archs:
        for dataset in datasets:
            # for cp in checkpoints:  
            base_attack_tasks.extend([f"/data/euodia/loss_traces/attacks.py --arch {arch} --gpu :0 --dataset {dataset} --attack AttackR --exp_id {arch}_mdlvl_{dataset}_step_no_ffcv"])
            # for n_shadows in [1]:
            #     base_attack_tasks.extend([f"/data/euodia/loss_traces/attacks.py --arch {arch} --gpu :0 --dataset {dataset} --attack RMIA --exp_id {arch}_mdlvl_{dataset}_step_no_ffcv --n_shadows {n_shadows}"])

    base_attack_tasks.extend([f"/data/euodia/loss_traces/attacks.py --arch vit-b-16 --gpu :0 --dataset CIFAR10 --attack AttackR --exp_id vit-b-16_mdlvl_CIFAR10_step_no_ffcv"])
    # archs = ["vgg16"]
    # datasets = ["CIFAR10"]
    # checkpoints = range(100, 200, 10)
    # for arch in archs:
    #     for dataset in datasets:
    #         for cp in checkpoints:  
    #             base_attack_tasks.extend([f"/data/euodia/loss_traces/attacks.py --arch {arch} --gpu :0 --dataset {dataset} --attack LiRA --exp_id {arch}_mdlvl_{dataset}_step_no_ffcv --checkpoint {cp}"])
    #         # for n_shadows in [1]:
             
    # for arch in ["vit-b-16"]:
    #     for dataset in ["CIFAR10"]:
    #         for n_shadows in [2, 4, 8, 16, 24, 32]:
    #             base_attack_tasks.extend([f"/data/euodia/loss_traces/attacks.py --arch {arch} --gpu :0 --dataset {dataset} --attack LiRA --exp_id {arch}_mdlvl_{dataset}_step_no_ffcv --n_shadows {n_shadows}"])
    
    print("BASE ATTACK TASKS", base_attack_tasks)
    # base_attack_tasks = [item for sublist in base_attack_tasks for item in sublist]
    cifar100_shadow_tasks = [item for sublist in cifar100_shadow_tasks for item in sublist]
    
    # cinic10_shadow_tasks = [
    #     # f"/data/euodia/loss_traces/main.py --track_computed_loss --arch wrn28-2 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.0005 --momentum 0.9 --scheduler cosine --exp_id wrn28-2_mdlvl_CINIC10_step_no_ffcv",
    #     # f"/data/euodia/loss_traces/main.py --track_computed_loss --arch rn-18 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.0005 --momentum 0.9 --scheduler cosine --exp_id rn-18_mdlvl_CINIC10_step_no_ffcv"
    # #     # [f"/data/euodia/loss_traces/main.py --arch rn-20 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00010 --momentum 0.9 --scheduler cosine --exp_id rn-20_mdlvl_CINIC10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in [0,
    # #     #     1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 32, 33, 34, 35, 36, 37, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57]],
    # [f"/data/euodia/loss_traces/main.py --arch densenet121 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.00050 --momentum 0.9 --scheduler cosine --exp_id densenet121_mdlvl_CINIC10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in [27, 31, 34, 45, 51, 52, 53]],
    #     # [f"/data/euodia/loss_traces/main.py --arch vgg16 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.01 --epochs 200 --checkpoint --augment --weight_decay 0 --momentum 0.9 --scheduler cosine --exp_id vgg16_mdlvl_CINIC10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(40,48)]
    # ]
    cinic10_shadow_tasks = [item for sublist in cinic10_shadow_tasks for item in sublist]
    
    runner = ExperimentRunner(servers, base_args, method_args, max_tasks_per_server=server_task_limits, progress_file="/home/euodia/all_attackrrr.json")
    # runner.distribute_tasks(cinic10_shadow_tasks)
    # runner.distribute_tasks(base_attack_tasks)
    # runner.distribute_tasks(dp_attack_tasks)

    # Create tasks for failed LiRA attacks
    failed_lira_tasks = []
    
    # # WRN28-2 failures
    # failed_lira_tasks.extend([
    #     f"/data/euodia/loss_traces/attacks.py --arch wrn28-2 --gpu :0 --dataset CIFAR100 --attack LiRA --exp_id wrn28-2_mdlvl_CIFAR100_step_no_ffcv --checkpoint 50 --compute_intermediate",
    #     f"/data/euodia/loss_traces/attacks.py --arch wrn28-2 --gpu :0 --dataset CINIC10 --attack LiRA --exp_id wrn28-2_mdlvl_CINIC10_step_no_ffcv --checkpoint 10 --compute_intermediate"
    # ])
    
    # # WRN28-10 failures
    # failed_lira_tasks.extend([
    #     f"/data/euodia/loss_traces/attacks.py --arch wrn28-10 --gpu :0 --dataset CIFAR100 --attack LiRA --exp_id wrn28-10_mdlvl_CIFAR100_step_no_ffcv --checkpoint 100 --compute_intermediate",
    #     f"/data/euodia/loss_traces/attacks.py --arch wrn28-10 --gpu :0 --dataset CINIC10 --attack LiRA --exp_id wrn28-10_mdlvl_CINIC10_step_no_ffcv --checkpoint 10 --compute_intermediate"
    # ])
    
    # WRN40-4 failures
    # failed_lira_tasks.extend([
    #     # f"/data/euodia/loss_traces/attacks.py --arch wrn40-4 --gpu :0 --dataset CIFAR10 --attack LiRA --exp_id wrn40-4_mdlvl_CIFAR10_step_no_ffcv --checkpoint 100 --compute_intermediate",
    #     f"/data/euodia/loss_traces/attacks.py --arch wrn40-4 --gpu :0 --dataset CIFAR100 --attack LiRA --exp_id wrn40-4_mdlvl_CIFAR100_step_no_ffcv --checkpoint 60 --compute_intermediate",
    #     # f"/data/euodia/loss_traces/attacks.py --arch wrn40-4 --gpu :0 --dataset CINIC10 --attack LiRA --exp_id wrn40-4_mdlvl_CINIC10_step_no_ffcv --checkpoint 100 --compute_intermediate"
    # ])
    
    # # RN-20 failures
    # failed_lira_tasks.extend([
    #     f"/data/euodia/loss_traces/attacks.py --arch rn-20 --gpu :0 --dataset CINIC10 --attack LiRA --exp_id rn-20_mdlvl_CINIC10_step_no_ffcv --checkpoint 100 --compute_intermediate"
    # ])
    
    # # RN-18 failures
    # failed_lira_tasks.extend([
    #     f"/data/euodia/loss_traces/attacks.py --arch rn-18 --gpu :0 --dataset CIFAR10 --attack LiRA --exp_id rn-18_mdlvl_CIFAR10_step_no_ffcv --checkpoint 100 --compute_intermediate",
    #     f"/data/euodia/loss_traces/attacks.py --arch rn-18 --gpu :0 --dataset CIFAR100 --attack LiRA --exp_id rn-18_mdlvl_CIFAR100_step_no_ffcv --checkpoint 100 --compute_intermediate",
    #     f"/data/euodia/loss_traces/attacks.py --arch rn-18 --gpu :0 --dataset CINIC10 --attack LiRA --exp_id rn-18_mdlvl_CINIC10_step_no_ffcv --checkpoint 100 --compute_intermediate"
    # ])
    
    # # MobileNetV2 failures
    # failed_lira_tasks.extend([
    #     f"/data/euodia/loss_traces/attacks.py --arch mobilenetv2 --gpu :0 --dataset CINIC10 --attack LiRA --exp_id mobilenetv2_mdlvl_CINIC10_step_no_ffcv --checkpoint 100 --compute_intermediate"
    # ])
    
    # VGG16 failures
    failed_lira_tasks.extend([
        f"/data/euodia/loss_traces/attacks.py --arch vgg16 --gpu :0 --dataset CIFAR10 --attack LiRA --exp_id vgg16_mdlvl_CIFAR10_step_no_ffcv --checkpoint 10 --compute_intermediate",
        f"/data/euodia/loss_traces/attacks.py --arch vgg16 --gpu :0 --dataset CIFAR10 --attack LiRA --exp_id vgg16_mdlvl_CIFAR10_step_no_ffcv --checkpoint 20 --compute_intermediate",
        f"/data/euodia/loss_traces/attacks.py --arch vgg16 --gpu :0 --dataset CIFAR10 --attack LiRA --exp_id vgg16_mdlvl_CIFAR10_step_no_ffcv --checkpoint 30 --compute_intermediate",
        f"/data/euodia/loss_traces/attacks.py --arch vgg16 --gpu :0 --dataset CIFAR10 --attack LiRA --exp_id vgg16_mdlvl_CIFAR10_step_no_ffcv --checkpoint 40 --compute_intermediate",
        f"/data/euodia/loss_traces/attacks.py --arch vgg16 --gpu :0 --dataset CIFAR10 --attack LiRA --exp_id vgg16_mdlvl_CIFAR10_step_no_ffcv --checkpoint 50 --compute_intermediate",
        f"/data/euodia/loss_traces/attacks.py --arch vgg16 --gpu :0 --dataset CIFAR10 --attack LiRA --exp_id vgg16_mdlvl_CIFAR10_step_no_ffcv --checkpoint 60 --compute_intermediate",
        f"/data/euodia/loss_traces/attacks.py --arch vgg16 --gpu :0 --dataset CIFAR10 --attack LiRA --exp_id vgg16_mdlvl_CIFAR10_step_no_ffcv --checkpoint 70 --compute_intermediate",
        f"/data/euodia/loss_traces/attacks.py --arch vgg16 --gpu :0 --dataset CIFAR10 --attack LiRA --exp_id vgg16_mdlvl_CIFAR10_step_no_ffcv --checkpoint 80 --compute_intermediate",
        f"/data/euodia/loss_traces/attacks.py --arch vgg16 --gpu :0 --dataset CIFAR10 --attack LiRA --exp_id vgg16_mdlvl_CIFAR10_step_no_ffcv --checkpoint 90 --compute_intermediate",

        # f"/data/euodia/loss_traces/attacks.py --arch vgg16 --gpu :0 --dataset CINIC10 --attack LiRA --exp_id vgg16_mdlvl_CINIC10_step_no_ffcv --checkpoint 100 --compute_intermediate"
    ])
    
    # # VGG11 failures
    # failed_lira_tasks.extend([
    #     f"/data/euodia/loss_traces/attacks.py --arch vgg11 --gpu :0 --dataset CIFAR100 --attack LiRA --exp_id vgg11_mdlvl_CIFAR100_step_no_ffcv --checkpoint 50 --compute_intermediate",
    #     f"/data/euodia/loss_traces/attacks.py --arch vgg11 --gpu :0 --dataset CINIC10 --attack LiRA --exp_id vgg11_mdlvl_CINIC10_step_no_ffcv --checkpoint 10 --compute_intermediate"
    # ])
    
    # Create tasks for failed model training
    failed_training_tasks = []
    
    # Training tasks for missing models
    failed_training_tasks.extend([
        # f"/data/euodia/loss_traces/main.py --track_computed_loss --arch wrn28-2 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 200 --checkpoint --augment --weight_decay 0.0005 --momentum 0.9 --scheduler cosine --exp_id wrn28-2_mdlvl_CINIC10_step_no_ffcv",
        # f"/data/euodia/loss_traces/main.py --track_computed_loss --arch wrn28-10 --gpu :0 --dataset CINIC10 --seed 2546 --batchsize 256 --lr 0.10 --epochs 100 --checkpoint --augment --weight_decay 0.0005 --momentum 0.9 --scheduler cosine --exp_id wrn28-10_mdlvl_CINIC10_step_no_ffcv",
        [f"/data/euodia/loss_traces/main.py --track_computed_loss --arch vgg16 --gpu :0 --dataset CIFAR10 --seed 2546 --batchsize 256 --lr 0.01 --epochs 200 --checkpoint --augment --weight_decay 0 --momentum 0.9 --scheduler cosine --exp_id vgg16_mdlvl_CIFAR10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in [2, 4, 6, 7, 8, 9, 13, 17, 18, 19, 21, 54, 23, 28, 29]]
    ])
    
    print("FAILED LIRA TASKS", failed_lira_tasks)
    print("FAILED TRAINING TASKS", failed_training_tasks)
    
    vit_target_task = [f"/data/euodia/loss_traces/main.py --track_computed_loss --arch vit-b-16 --gpu :0 --dataset CIFAR10 --seed 2546 --batchsize 256 --lr 0.02 --epochs 50 --augment --momentum 0.9 --scheduler cosine --exp_id vit-b-16_mdlvl_CIFAR10_step_no_ffcv"]
    vit_shadow_tasks = [f"/data/euodia/loss_traces/main.py --arch vit-b-16 --gpu :0 --dataset CIFAR10 --seed 2546 --batchsize 256 --lr 0.02 --epochs 50 --augment --momentum 0.9 --scheduler cosine --exp_id vit-b-16_mdlvl_CIFAR10_step_no_ffcv --shadow_count 64 --model_start {i} --model_stop {i+1}" for i in range(51, 64)]
    # vit_shadow_tasks = [item for sublist in vit_shadow_tasks for item in sublist]
    # Distribute the failed tasks
    runner.distribute_tasks(base_attack_tasks)

