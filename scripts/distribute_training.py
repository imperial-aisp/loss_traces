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

MODEL_DIR = '/data_2/euodia/trained_models'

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
        self.max_tasks_per_server = max_tasks_per_server
        self.reconnect_backoff = [60, 120, 300, 600]  # Progressive backoff delays in seconds

        # Task management
        self.task_queue = Queue()
        self.active_tasks = set()  # Track currently running tasks
        self.completed_tasks = self._load_progress()
        self.task_progress = {}  # Track progress of individual shadow models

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

    def get_available_server(self):
        """Get an available server from the pool with improved error handling."""
        with self.server_lock:
            available_servers = [
                (server, status) for server, status in self.server_status.items()
                if status["available"] and
                   status["running_tasks"] < self.max_tasks_per_server
            ]
            # print(self.server_status)
            if not available_servers:
                return None

            # Select server with least running tasks
            server, status = min(available_servers, key=lambda x: x[1]["running_tasks"])
            status["running_tasks"] += 1
            if status["running_tasks"] >= self.max_tasks_per_server:
                status["available"] = False

            self.logger.info(f"Allocated server {server} (running tasks: {status['running_tasks']})")
            return server

    def release_server(self, server, task_succeeded=True):
        """Release a server back to the pool with status tracking."""
        with self.server_lock:
            status = self.server_status[server]
            status["running_tasks"] = max(0, status["running_tasks"] - 1)
            status["available"] = True

            # if task_succeeded:
            #     status["consecutive_failures"] = 0
            # else:
            #     status["consecutive_failures"] += 1
            #     if status["consecutive_failures"] >= 3:
            #         self.logger.warning(f"Server {server} marked as unstable due to consecutive failures")
            #         status["available"] = False

            self.logger.info(f"Released server {server} (running tasks: {status['running_tasks']})")

    def check_shadow_status(self, exp_id):
        shadow_idx = 0
        model_dir = os.path.join(MODEL_DIR, exp_id)
        while True:
            model_path = Path(model_dir) / f'shadow_{shadow_idx}'
            if not model_path.is_file():
                break
            shadow_idx +=1
        return shadow_idx

    def run_training_on_server(self, server, command):
        """Run the training script with improved error handling and logging."""
        task_id = f"{server}:{command}"

        def strip_task_id(task):
            t = re.sub(r'\s*--gpu\s*:[0-9]+', '', task).split(':')
            return t[1] if len(t) > 1 else t

        if any([re.sub(r'\s*--gpu\s*:[0-9]+', '', command) in strip_task_id(x) for x in self.completed_tasks]):
            self.logger.info(f"Skipping completed task: {task_id}")
            self.release_server(server)
            return True

        print("COMPLETED TASKS:", len(self.completed_tasks))
        if task_id in self.completed_tasks:
            self.logger.info(f"Skipping completed task: {task_id}")
            self.release_server(server)
            return True

        if task_id in self.active_tasks:
            self.logger.warning(f"Task {task_id} is already running, skipping")
            self.release_server(server)
            return False

        self.active_tasks.add(task_id)

        full_command = f'cd /data_2/euodia && source ~/venv2/bin/activate && python3 {command}'
        if server in ["euodia@146-169-11-223.dsi.ic.ac.uk","euodia@146-169-11-214.dsi.ic.ac.uk"]:
            full_command = full_command.replace("~/venv2", "/data_2/euodia/myenv")
            print("replaced", full_command)



        try:
            self.logger.info(f"Starting task on {server}: {command}")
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
                output = process.stdout.readline()
                # print("OUTPUT: ", output)
                # if output == '' and process.poll() is not None:
                #     break
                if output:
                    # output = output.strip()
                    sys.stdout.write(output)
                    sys.stdout.flush()
                    if ("Finished training" in output):
                            # or "SAVING TRAINED MODEL" in output):
                        self.completed_tasks.add(task_id)
                        self._save_progress()
                        self.release_server(server, True)
                        self.logger.info(f"Successfully completed task {task_id}")
                        break
                # print(process.stderr.read())
                # Check if process has ended
                return_code = process.poll()
                if return_code is not None:
                    # Process has ended
                    # stderr = process.stderr.read()
                    # sys.stderr.write(output)
                    # sys.stderr.flush()
                    if return_code != 0:
                        self.logger.error(f"Task failed on {server} with return code {return_code}")
                        stderr = process.stderr.read()
                        sys.stderr.write(output)
                        self.logger.error(f"stderr: {stderr}")
                        self.release_server(server, False)
                        return False
                    break

                time.sleep(0.1)

            # Clean up
            process.stdout.close()
            process.stderr.close()
            # process.terminate()
            return True

        except subprocess.TimeoutExpired:
            self.logger.error(f"Task {task_id} timed out on {server}")
            self.release_server(server, False)
            return False
        except Exception as e:
            self.logger.error(f"Unexpected error running task {task_id} on {server}: {str(e)}")
            self.release_server(server, False)
            return False
        finally:
            self.active_tasks.remove(task_id)
            # if 'process' in locals():
            #     try:
            #         process.terminate()
            #         process.wait(timeout=5)
            #     except:
            #         process.kill()

    def worker(self):
        """Worker function with improved error handling and shutdown support."""
        while not self.shutdown_flag.is_set():
            try:
                server = self.get_available_server()
                if not server:
                    print("No available servers, trying again")
                    time.sleep(5)
                    continue
                try:
                    command = self.task_queue.get_nowait()
                except Empty:
                    self.release_server(server)
                    break

                success = self.run_training_on_server(server, command)
                if not success:
                    self.task_queue.put(command)
                self.task_queue.task_done()

            except Exception as e:
                self.logger.error(f"Worker error: {str(e)}")
                continue

    def distribute_tasks(self, taskset):
        """Distribute tasks with improved monitoring and error handling."""
        # Initialize the task queue
        for idx, task in enumerate(taskset):
            task = task.replace(":0", ":1") if idx % 2 == 1 else task
            self.task_queue.put(task)

        total_tasks = self.task_queue.qsize()
        self.logger.info(f"Starting distribution of {total_tasks} tasks")

        # Create workers
        num_workers = len(self.servers) * self.max_tasks_per_server
        workers = []
        for i in range(num_workers):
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
            base_args = self.base_args['base_args_template'].format(
                remote_path=self.base_args['remote_path'],
                gpu=self.base_args['gpu'],
                dataset=self.base_args['dataset'],
                seed=self.base_args['seed'],
                batchsize=self.base_args['bs'],
                lr=self.base_args['lr'],
                epochs=self.base_args['epochs'],
                model_start=self.base_args['model_start'],
                shadow_count=self.base_args['shadow_count'],
                arch=arch
            )
            exp_id = f"{arch}_default"

            base_args = base_args.replace("--model_start 0", f"--model_start {self.check_shadow_status(exp_id)}")

            taskset.append(base_args + f" --exp_id {arch}_default")
            for key, exp in self.method_args.items():
                exp_id = f"{arch}_{key}"
                if key == "clip_norm":
                    exp_id = exp_id + f"_{self.base_args['clip_norm']}"
                elif key == "weight_decay":
                    exp_id = exp_id + f"_{self.base_args['weight_decay']}"
                base_args = base_args.replace("--model_start 0", f"--model_start {self.check_shadow_status(exp_id)}")
                # taskset.append(base_args + exp + f" --exp_id {exp_id}")

                taskset.append(base_args + f" --exp_id {exp_id}")
        # if self.base_args["base_args_template"] == modes["shadows"]:
        return taskset

if __name__ == "__main__":
    servers = {
        "asahi": "euodia@146-169-11-223.dsi.ic.ac.uk",
        # "cozonac": "euodia@146-169-8-106.dsi.ic.ac.uk",
        "dab": "euodia@146-169-8-100.dsi.ic.ac.uk",
        # "ciorba": "euodia@146-169-8-97.dsi.ic.ac.uk",
        "moretti": "euodia@146-169-11-77.dsi.ic.ac.uk",
        "tofu": "euodia@146-169-11-214.dsi.ic.ac.uk"
    }

    modes = {
        "target": "{remote_path}/main.py --arch {arch} --track_computed_loss --gpu {gpu} --dataset {dataset} --seed {seed} --batchsize {batchsize} --lr {lr} --epochs {epochs} --checkpoint",
        "shadows": "{remote_path}/main.py --arch {arch} --track_computed_loss --gpu {gpu} --dataset {dataset} --seed {seed} --batchsize {batchsize} --lr {lr} --epochs {epochs} --checkpoint --model_start {model_start} --model_stop {shadow_count} --shadow_count {shadow_count}",
        ##TODO: Replace with new attack script
        "attack": "{remote_path}/attacks.py --arch {arch} --gpu {gpu} --attack LiRA --dataset {dataset}"
    }

    base_args = {
        # "norm_tracker_path": "/home/euodia/loss_traces",
        "remote_path": "/data_2/euodia/loss_traces",
        "cpus": "19-20",
        "gpu": ":0",
        "dataset": "CIFAR10",
        "epochs": 100,
        "lr": 0.05,
        "bs": 64,
        "dual_count": 1,
        "seed": 34568,
        "weight_decay": 0.001,
        "clip_norm": 0.5,
        "shadow_count": 64,
        "model_start": 0,
        "models": ["wrn28-2", "rn-18"],
        # "models": ["wrn28-10"],
            # ["rn-20", "wrn28-2", "rn-18"],
                   # "vgg11"],
        # "models":["rn-20", "rn-18"],
        "base_args_template": modes["attack"]
    }

    #TODO: REDO these- is it shadow model or target that's fucked?
    #wrn28-2 and rn-18 trained with moduleValidator
    #rn-20, wrn2810 and simpleconvnet were not? redo if major issue. only private and clipnorm models need it

    method_args = {
        "weight_decay": f" --weight_decay {base_args['weight_decay']}",
        ##TODO: Train when possible
        "private": " --private",
        "clip_norm": f" --clip_norm {base_args['clip_norm']}",
        "augment": " --augment"
    }

    # Example of how to use the dynamic task system
    runner = ExperimentRunner(servers, base_args, method_args, max_tasks_per_server=2, progress_file = "/home/euodia/experiment_progress_attack.json")
    initial_taskset = runner.generate_taskset()
    runner.distribute_tasks(initial_taskset)

    # base_args["base_args_template"] = modes["shadows"]
    # runner = ExperimentRunner(servers, base_args, method_args, max_tasks_per_server=6, progress_file = "/home/euodia/experiment_progress_lira.json")
    # initial_taskset = runner.generate_taskset()
    # runner.distribute_tasks(initial_taskset)
