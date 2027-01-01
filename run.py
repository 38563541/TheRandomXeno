import torch
import numpy as np
import argparse
import os
import pickle
from utils import print_and_log, get_log_files, TestAccuracies, loss, aggregate_accuracy, verify_checkpoint_dir, task_confusion
from model import CNN_TRX
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Quiet TensorFlow warnings
import tensorflow as tf

from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.tensorboard import SummaryWriter
import torchvision
import video_reader
import random 
import math   # 1216
import time   # 1217


def main():
    learner = Learner()
    learner.run()


def cosine_lr_lambda(warmup_iters, total_iters):
    """1216: verbatim from the old repo (~/Documents/work/trx run.py:241-251, exp/1128-recipe-grid). t = number of scheduler.step() calls."""
    def f(t):
        if warmup_iters > 0 and t < warmup_iters:
            return t / warmup_iters
        if t >= total_iters:
            return 0.0
        span = max(1, total_iters - warmup_iters)
        return 0.5 * (1.0 + math.cos(math.pi * (t - warmup_iters) / span))
    return f


class Learner:
    def __init__(self):
        self.args = self.parse_command_line()
        if self.args.seed is not None:  # 1202
            random.seed(self.args.seed)
            np.random.seed(self.args.seed)
            torch.manual_seed(self.args.seed)
            torch.cuda.manual_seed_all(self.args.seed)

        if getattr(self.args, "deterministic", False):   # 1217
            torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        self.checkpoint_dir, self.logfile, self.checkpoint_path_validation, self.checkpoint_path_final \
            = get_log_files(self.args.checkpoint_dir, self.args.resume_from_checkpoint, False)

        print_and_log(self.logfile, "Options: %s\n" % self.args)
        print_and_log(self.logfile, "Checkpoint Directory: %s\n" % self.checkpoint_dir)

        self.writer = SummaryWriter()
        
        gpu_device = 'cuda'
        self.device = torch.device(gpu_device if torch.cuda.is_available() else 'cpu')
        self.model = self.init_model()
        if getattr(self.args, "reseed_after_init", False):   # 0101d: episodes independent of how much RNG the head's init used (ts 2 vs ts 2 3)
            random.seed(self.args.seed); np.random.seed(self.args.seed); torch.default_generator.manual_seed(self.args.seed)
        self.train_set, self.validation_set, self.test_set = self.init_data()

        self.vd = video_reader.VideoDataset(self.args)
        self.video_loader = torch.utils.data.DataLoader(self.vd, batch_size=1, num_workers=self.args.num_workers)
        if getattr(self.args, "val_every", 0) > 0:   # 1217: separate loader over the same dataset object for validation (no RNG use at construction)
            self.val_loader = torch.utils.data.DataLoader(self.vd, batch_size=1, num_workers=self.args.num_workers)
        
        self.loss = loss
        self.accuracy_fn = aggregate_accuracy
        
        if self.args.opt == "adam":
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        elif self.args.opt == "sgd":
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.args.learning_rate)
        # 1216 --momentum / --weight_decay (old repo run.py:338-348): only when one is non-zero; all parameters, no param groups.
        _mom, _wd = float(getattr(self.args, "momentum", 0.0) or 0.0), float(getattr(self.args, "weight_decay", 0.0) or 0.0)
        if (_mom != 0.0 or _wd != 0.0) and self.args.opt == "sgd":
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.args.learning_rate, momentum=_mom, weight_decay=_wd)
        self.test_accuracies = TestAccuracies(self.test_set)
        
        self.scheduler = MultiStepLR(self.optimizer, milestones=self.args.sch, gamma=0.1)
        # 1216 --lr_sched cosine (old repo run.py:241-251, 359-366): LambdaLR stepped once per training task (iteration);
        # warmup t/warmup, then 0.5(1+cos(pi (t-warmup)/(total-warmup))), 0 for t >= total; total = --sched_total (default -i).
        if getattr(self.args, "lr_sched", "const") == "cosine":
            from torch.optim.lr_scheduler import LambdaLR
            _total = self.args.sched_total if getattr(self.args, "sched_total", None) else self.args.training_iterations
            self.scheduler = LambdaLR(self.optimizer, lr_lambda=cosine_lr_lambda(int(self.args.warmup), _total))
        
        self.start_iteration = 0
        if self.args.resume_from_checkpoint:
            self.load_checkpoint()
        self.optimizer.zero_grad()

    def init_model(self):
        model = CNN_TRX(self.args)
        model = model.to(self.device) 
        if self.args.num_gpus > 1:
            model.distribute_model()
        return model

    def init_data(self):
        train_set = [self.args.dataset]
        validation_set = [self.args.dataset]
        test_set = [self.args.dataset]
        return train_set, validation_set, test_set


    """
    Command line parser
    """
    def parse_command_line(self):
        parser = argparse.ArgumentParser()

        parser.add_argument("--dataset", choices=["ssv2", "ssv2small", "kinetics", "hmdb", "ucf"], default="ssv2", help="Dataset to use.")
        parser.add_argument("--learning_rate", "-lr", "--lr", type=float, default=0.001, help="Learning rate. (1216: also --lr)")
        parser.add_argument("--momentum", type=float, default=0.0, help="1216: SGD momentum (old repo recipe 0.9). Default 0 = unchanged.")
        parser.add_argument("--weight_decay", type=float, default=0.0, help="1216: SGD weight decay on all parameters (old repo recipe 5e-4). Default 0 = unchanged.")
        parser.add_argument("--lr_sched", choices=["const", "cosine"], default="const", help="1216: const = unchanged (MultiStepLR with --sch); cosine = old repo LambdaLR (per training task).")
        parser.add_argument("--warmup", type=int, default=0, help="1216: linear warmup length in training tasks for --lr_sched cosine (old repo 500).")
        parser.add_argument("--sched_total", type=int, default=None, help="1216: cosine schedule length in training tasks (default -i). Old repo: 10000 (= its -i).")
        parser.add_argument("--deterministic", default=False, action="store_true", help="1217: cudnn.deterministic=True, benchmark=False (for the U2 equivalence runs). Default off.")
        parser.add_argument("--val_every", type=int, default=0, help="1217: evaluate on the val classes (vallist) every N training tasks. Default 0 = off.")
        parser.add_argument("--val_tasks", type=int, default=2000, help="1217: number of val tasks per evaluation.")
        parser.add_argument("--val_seed", type=int, default=10001, help="1217: fixed seed for the val episodes.")
        parser.add_argument("--dagg_distance", choices=["l2_tau", "cos_temp"], default="l2_tau", help="1216: --delayed_agg distance: l2_tau = -d^2/tau (unchanged); cos_temp = old repo cosine (1 - cos) Hausdorff, logits x learnable exp(log s), s init 10, tau unused.")
        parser.add_argument("--tasks_per_batch", type=int, default=16, help="Number of tasks between parameter optimizations.")
        parser.add_argument("--checkpoint_dir", "-c", default=None, help="Directory to save checkpoint to.")
        parser.add_argument("--test_model_path", "-m", default=None, help="Path to model to load and test.")
        parser.add_argument("--training_iterations", "-i", type=int, default=100020, help="Number of meta-training iterations.")
        parser.add_argument("--resume_from_checkpoint", "-r", dest="resume_from_checkpoint", default=False, action="store_true", help="Restart from latest checkpoint.")
        parser.add_argument("--way", type=int, default=5, help="Way of each task.")
        parser.add_argument("--shot", type=int, default=5, help="Shots per class.")
        parser.add_argument("--query_per_class", type=int, default=5, help="Target samples (i.e. queries) per class used for training.")
        parser.add_argument("--query_per_class_test", type=int, default=1, help="Target samples (i.e. queries) per class used for testing.")
        parser.add_argument('--test_iters', nargs='+', type=int, help='iterations to test at. Default is for ssv2 otam split.', default=[75000])
        parser.add_argument("--num_test_tasks", type=int, default=10000, help="number of random tasks to test on.")
        parser.add_argument("--print_freq", type=int, default=1000, help="print and log every n iterations.")
        parser.add_argument("--seq_len", type=int, default=8, help="Frames per video.")
        parser.add_argument("--num_workers", type=int, default=10, help="Num dataloader workers.")
        parser.add_argument("--method", choices=["resnet18", "resnet34", "resnet50"], default="resnet50", help="method")
        parser.add_argument("--trans_linear_out_dim", type=int, default=1152, help="Transformer linear_out_dim")
        parser.add_argument("--opt", choices=["adam", "sgd"], default="sgd", help="Optimizer")
        parser.add_argument("--trans_dropout", type=int, default=0.1, help="Transformer dropout")
        parser.add_argument("--save_freq", type=int, default=5000, help="Number of iterations between checkpoint saves.")
        parser.add_argument("--img_size", type=int, default=224, help="Input image size to the CNN after cropping.")
        parser.add_argument('--temp_set', nargs='+', type=int, help='cardinalities e.g. 2,3 is pairs and triples', default=[2,3])
        parser.add_argument("--scratch", choices=["bc", "bp", "local"], default="bp", help="directory containing dataset, splits, and checkpoint saves. 1202: 'local' = ~/trx_data/baseline_1202, 1 GPU, 3 workers.")
        parser.add_argument("--seed", type=int, default=None, help="1202: seed python/numpy/torch RNGs. Default None = no seeding (upstream behaviour).")
        parser.add_argument("--num_gpus", type=int, default=1, help="Number of GPUs to split the ResNet over")
        parser.add_argument("--debug_loader", default=False, action="store_true", help="Load 1 vid per class for debugging")
        parser.add_argument("--split", type=int, default=7, help="Dataset split.")
        parser.add_argument('--sch', nargs='+', type=int, help='iters to drop learning rate', default=[1000000])
        parser.add_argument("--delayed_agg", default=False, action="store_true", help="1207: B1 head (no prototype aggregation; bidirectional mean-Hausdorff over the pooled support tuples) per cardinality. Default off.")
        parser.add_argument("--delayed_agg_pure", default=False, action="store_true", help="1207b: TRX head (same k/v linear, norm_k) without attention/prototype; pooled support value tuples, bidirectional mean-Hausdorff. Default off.")
        parser.add_argument("--logit_temp", type=float, default=1.0, help="1207b: logit = -distance / logit_temp for --delayed_agg / --delayed_agg_pure (1211: also --trx_norm_v). Default 1 = unchanged.")
        parser.add_argument("--dagg_video_mean", default=False, action="store_true", help="0101 whole-video mean: --delayed_agg head where each video's 8 frame features are averaged (after the same dropout the positional encoding applies, no positional add, no tuples, no attention) -> Linear(2048->1152) -> LayerNorm -> one vector per video; distance clamp(1 - cos, 0, 2) to the class vector (K > 1: mean of the videos' frame means), logit -d (x the learnable scale of --dagg_distance cos_temp). The new Linear is created inside torch.random.fork_rng (seed 101) so the post-init RNG equals the flag-off model (same tasks); the unused tuple Linear stays (no gradient). Default off.")
        parser.add_argument("--trx_cos_temp", default=False, action="store_true", help="1231 step 3.5: TRX head with LayerNorm on the values (1211 norm_v path), distance = mean over tuples of clamp(1 - cos(query value, prototype), 0, 2), one learnable logit scale (log s, init 10) shared by the heads on the head-averaged logits (as --dagg_distance cos_temp). Attention, tuples, linear maps unchanged. Default off.")
        parser.add_argument("--dagg_support_mean", default=False, action="store_true", help="1231 merged: --delayed_agg pooled path: all support tuples of a class averaged BEFORE the LayerNorm into ONE vector, then LayerNorm; the query keeps its tuples; same distance / temperature / bidirectional aggregation. Default off.")
        parser.add_argument("--dagg_one_way", default=False, action="store_true", help="1231 one-way: --delayed_agg distance = query->support term only, weight 1 (instead of 0.5 x each direction). Default off.")
        parser.add_argument("--trx_uniform_attn", default=False, action="store_true", help="1231 (inference check): TRX head attention weights replaced by uniform 1 / (K * T). Default off.")
        parser.add_argument("--dagg_pick", default=False, action="store_true", help="1230b: with --dagg_pool position_mean: pick-then-average (per query tuple, the nearest tuple of EACH support video (post-LayerNorm distance), their pre-LayerNorm mean -> LayerNorm -> distance; S->Q per video then mean over K). Default off.")
        parser.add_argument("--trx_hard_attn", default=False, action="store_true", help="1230b: TRX head attention forward = one-hot of the max weight (straight-through softmax gradient). Default off.")
        parser.add_argument("--support_crop_r", type=float, default=1.0, help="1230b (test only): each SUPPORT video independently uses a random contiguous interval of length r * n_frames (8 frames evenly inside); 1.0 = off.")
        parser.add_argument("--support_crop_seed", type=int, default=31, help="1230b: seed of the private crop RNG (per task index and support slot).")
        parser.add_argument("--trx_norm_v", default=False, action="store_true", help="1211: TRX head with LayerNorm (the defined-but-unused norm_v) on the value tuples of support and query. Default off.")
        parser.add_argument("--dagg_pool", choices=["pooled", "per_video_mean", "position_mean"], default="pooled", help="1211: --delayed_agg class distance: pooled = Hausdorff to the pooled tuples of the K support videos (default); per_video_mean = mean over the K videos of the per-video Hausdorff; 1213 position_mean = per tuple position, mean of the K videos' pre-LayerNorm embeddings, then LayerNorm -> T class tuples.")
        parser.add_argument("--head_scale_ema", default=False, action="store_true", help="1214: rescale each head's logits by s_ref/s_h (EMA 0.99 of per-query logit range on training batches) before averaging. Default off.")
        parser.add_argument("--ln_no_affine", default=False, action="store_true", help="1214: --delayed_agg heads' LayerNorm without learnable weight/bias. Default off.")
        parser.add_argument("--log_head_range", default=False, action="store_true", help="1214: log every print_freq tasks the mean per-query logit range of each head on the training batches (logging only).")
        parser.add_argument("--norm_meanstd", default=False, action="store_true", help="1215: normalise input clips with HyRSM mean 0.45 / std 0.225 (all clips, train and test). Default off.")
        parser.add_argument("--query_aug", default=False, action="store_true", help="1215: HyRSM query-only horizontal flip + ColorJitter on training queries, private RNG (episodes unchanged). Default off.")
        parser.add_argument("--zip_from_disk", default=False, action="store_true", help="0101d: read JPEGs from the (ZIP_STORED) dataset zip on disk instead of loading the zip into RAM; every process opens its own file. Default off.")
        parser.add_argument("--save_task_acc", default=False, action="store_true", help="0101d: save the per-task test accuracies to the checkpoint dir. Default off.")
        parser.add_argument("--reseed_after_init", default=False, action="store_true", help="0101d: re-seed the CPU RNGs (python, numpy, torch) with --seed right after the model is built, so models whose heads use different amounts of RNG at init get the same episodes. Default off.")
        parser.add_argument("--query_aug_no_flip", default=False, action="store_true", help="0101c: --query_aug without its horizontal flip (ColorJitter kept). The flip's random draw is still consumed, so the jitter parameters equal the flag-off ones. Default off.")
        parser.add_argument("--train_no_flip", default=False, action="store_true", help="0101c: no RandomHorizontalFlip in the base TRX training transform (applied upstream to every training clip, also for SSv2). The draw is still consumed, so episodes and crops equal the flag-off ones. Default off.")
        parser.add_argument("--grad_ckpt",default=False, action="store_true", help="1202: gradient checkpointing of the ResNet (checkpoint_sequential, 8 segments). Default off.")

        args = parser.parse_args()
        
        if args.scratch == "bc":
            args.scratch = "/mnt/storage/home/tp8961/scratch"
        elif args.scratch == "bp":
            args.num_gpus = 4
            # this is low becuase of RAM constraints for the data loader
            args.num_workers = 3
            args.scratch = "/work/tp8961"
        elif args.scratch == "local":
            # 1202: same as "bp" except the path and 1 GPU (we have one 12 GB card)
            args.num_gpus = 1
            args.num_workers = 3
            args.scratch = os.path.expanduser("~/trx_data/baseline_1202")

        if args.grad_ckpt:
            # 1202: allocator setting only (no effect on results); must be set before CUDA is first used.
            # Reduces reserved-but-unallocated fragmentation so 5-shot stays under 11 GiB.
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            print("PYTORCH_CUDA_ALLOC_CONF=%s (cuda initialized yet: %s)" % (os.environ["PYTORCH_CUDA_ALLOC_CONF"], torch.cuda.is_initialized()))

        if args.checkpoint_dir == None:
            print("need to specify a checkpoint dir")
            exit(1)

        if (args.method == "resnet50") or (args.method == "resnet34"):
            args.img_size = 224
        if args.method == "resnet50":
            args.trans_linear_in_dim = 2048
        else:
            args.trans_linear_in_dim = 512
        
        if args.dataset == "ssv2":
            args.traintestlist = os.path.join(args.scratch, "video_datasets/splits/somethingsomethingv2TrainTestlist")
            args.path = os.path.join(args.scratch, "video_datasets/data/somethingsomethingv2_256x256q5_7l8.zip")
        elif args.dataset == "ssv2small":   # 0101c: SSv2-Small (CMN split, use --split 3)
            args.traintestlist = os.path.expanduser("~/trx_data/ssv2/trx/splits")
            args.path = os.path.expanduser("~/trx_data/ssv2/trx/ssv2small_256q5_fps10.zip")
        elif args.dataset == "kinetics":
            args.traintestlist = os.path.join(args.scratch, "video_datasets/splits/kineticsTrainTestlist")
            args.path = os.path.join(args.scratch, "video_datasets/data/kinetics_256q5_1.zip")
        elif args.dataset == "ucf":
            args.traintestlist = os.path.join(args.scratch, "video_datasets/splits/ucfTrainTestlist")
            args.path = os.path.join(args.scratch, "video_datasets/data/UCF-101_320.zip")
        elif args.dataset == "hmdb":
            args.traintestlist = os.path.join(args.scratch, "video_datasets/splits/hmdb51TrainTestlist")
            args.path = os.path.join(args.scratch, "video_datasets/data/hmdb51_256q5.zip")

        return args

    def run(self):
        config = tf.compat.v1.ConfigProto()
        config.gpu_options.allow_growth = True
        with tf.compat.v1.Session(config=config) as session:
                train_accuracies = []
                losses = []
                total_iterations = self.args.training_iterations

                iteration = self.start_iteration
                hr_sum, hr_n = None, 0   # 1214 --log_head_range accumulators
                for task_dict in self.video_loader:
                    if iteration >= total_iterations:
                        break
                    iteration += 1
                    torch.set_grad_enabled(True)

                    task_loss, task_accuracy = self.train_task(task_dict)
                    if getattr(self.args, "log_head_range", False):   # 1214 logging only
                        hr_sum = self.model.last_head_ranges if hr_sum is None else hr_sum + self.model.last_head_ranges
                        hr_n += 1
                    train_accuracies.append(task_accuracy)
                    losses.append(task_loss)

                    # optimize
                    if ((iteration + 1) % self.args.tasks_per_batch == 0) or (iteration == (total_iterations - 1)):
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                    self.scheduler.step()
                    if (iteration + 1) % self.args.print_freq == 0:
                        # print training stats
                        print_and_log(self.logfile,'Task [{}/{}], Train Loss: {:.7f}, Train Accuracy: {:.7f}'
                                      .format(iteration + 1, total_iterations, torch.Tensor(losses).mean().item(),
                                              torch.Tensor(train_accuracies).mean().item()))
                        train_accuracies = []
                        losses = []
                        if getattr(self.args, "log_head_range", False):
                            print_and_log(self.logfile, 'HeadRange [{}/{}]: per-head mean per-query logit range on the last {} training tasks = {}{}'.format(
                                iteration + 1, total_iterations, hr_n, [round(x, 5) for x in (hr_sum / hr_n).tolist()],
                                '' if not getattr(self.args, "head_scale_ema", False) else '; head_scale s_h = {}'.format([round(x, 5) for x in self.model.head_scale.tolist()])))
                            hr_sum, hr_n = None, 0
                        if getattr(self.args, "val_every", 0) > 0 and getattr(self.model, "cos_temp", False):   # 1217: temperature trajectory
                            print_and_log(self.logfile, 'LogitScale [{}/{}]: {:.5f}'.format(iteration + 1, total_iterations, torch.exp(self.model.log_logit_scale.detach()).item()))

                    if ((iteration + 1) % self.args.save_freq == 0) and (iteration + 1) != total_iterations:
                        self.save_checkpoint(iteration + 1)


                    if getattr(self.args, "val_every", 0) > 0 and (iteration + 1) % self.args.val_every == 0:   # 1217: before the test at the same iteration
                        self.validate(iteration + 1, total_iterations)

                    if ((iteration + 1) in self.args.test_iters) and (iteration + 1) != total_iterations:
                        accuracy_dict = self.test(session)
                        print(accuracy_dict)
                        self.test_accuracies.print(self.logfile, accuracy_dict)

                # save the final model
                torch.save(self.model.state_dict(), self.checkpoint_path_final)

        self.logfile.close()

    def train_task(self, task_dict):
        context_images, target_images, context_labels, target_labels, real_target_labels, batch_class_list = self.prepare_task(task_dict)

        model_dict = self.model(context_images, context_labels, target_images)
        target_logits = model_dict['logits']

        task_loss = self.loss(target_logits, target_labels, self.device) / self.args.tasks_per_batch
        task_accuracy = self.accuracy_fn(target_logits, target_labels)

        task_loss.backward(retain_graph=False)

        return task_loss, task_accuracy

    def validate(self, it, total):
        """1217 --val_every: evaluate --val_tasks tasks from the val classes (vallist). The val episodes come from a fixed seed
        (--val_seed) applied right before the val iterator is created (the iterator draws its worker seed from the main-process
        torch RNG), so every evaluation sees the same tasks. All RNG states (torch CPU, all CUDA devices, python, numpy) are saved
        before and restored after; model.eval() + no_grad; the training iterator is not touched."""
        st = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, random.getstate(), np.random.get_state())
        random.seed(self.args.val_seed); np.random.seed(self.args.val_seed); torch.manual_seed(self.args.val_seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(self.args.val_seed)
        was_training = self.model.training
        self.model.eval(); self.vd.train = False; self.vd.eval_split = "val"; acc = []; t0 = time.time()
        try:
            with torch.no_grad():
                for n, task_dict in enumerate(self.val_loader):
                    if n >= self.args.val_tasks: break
                    ci, ti, cl, tl, _, _ = self.prepare_task(task_dict)
                    acc.append(self.accuracy_fn(self.model(ci, cl, ti)["logits"], tl).item())
        finally:
            self.vd.train = True; self.vd.eval_split = "test"; self.model.train(was_training)
            torch.set_rng_state(st[0])
            if st[1] is not None: torch.cuda.set_rng_state_all(st[1])
            random.setstate(st[2]); np.random.set_state(st[3])
        a = np.array(acc)
        print_and_log(self.logfile, "Val [{}/{}]: {:.4f} +/- {:.4f} ({} tasks, val_seed {}, {:.0f} s)".format(it, total, a.mean() * 100.0, 196.0 * a.std() / np.sqrt(len(a)), len(a), self.args.val_seed, time.time() - t0))

    def test(self, session):
        self.model.eval()
        with torch.no_grad():

                self.video_loader.dataset.train = False
                accuracy_dict ={}
                accuracies = []
                iteration = 0
                item = self.args.dataset
                for task_dict in self.video_loader:
                    if iteration >= self.args.num_test_tasks:
                        break
                    iteration += 1

                    context_images, target_images, context_labels, target_labels, real_target_labels, batch_class_list = self.prepare_task(task_dict)
                    model_dict = self.model(context_images, context_labels, target_images)
                    target_logits = model_dict['logits']
                    accuracy = self.accuracy_fn(target_logits, target_labels)
                    accuracies.append(accuracy.item())
                    del target_logits

                accuracy = np.array(accuracies).mean() * 100.0
                confidence = (196.0 * np.array(accuracies).std()) / np.sqrt(len(accuracies))

                accuracy_dict[item] = {"accuracy": accuracy, "confidence": confidence}
                if getattr(self.args, "save_task_acc", False):   # 0101d: per-task test accuracies (paired CIs between runs with equal episodes)
                    np.save(os.path.join(self.checkpoint_dir, "test_task_acc_%d.npy" % len(accuracies)), np.array(accuracies))
                self.video_loader.dataset.train = True
        self.model.train()
        
        return accuracy_dict


    def prepare_task(self, task_dict, images_to_device = True):
        context_images, context_labels = task_dict['support_set'][0], task_dict['support_labels'][0]
        target_images, target_labels = task_dict['target_set'][0], task_dict['target_labels'][0]
        real_target_labels = task_dict['real_target_labels'][0]
        batch_class_list = task_dict['batch_class_list'][0]

        if images_to_device:
            context_images = context_images.to(self.device)
            target_images = target_images.to(self.device)
        context_labels = context_labels.to(self.device)
        target_labels = target_labels.type(torch.LongTensor).to(self.device)

        return context_images, target_images, context_labels, target_labels, real_target_labels, batch_class_list  

    def shuffle(self, images, labels):
        """
        Return shuffled data.
        """
        permutation = np.random.permutation(images.shape[0])
        return images[permutation], labels[permutation]


    def save_checkpoint(self, iteration):
        d = {'iteration': iteration,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict()}

        torch.save(d, os.path.join(self.checkpoint_dir, 'checkpoint{}.pt'.format(iteration)))
        torch.save(d, os.path.join(self.checkpoint_dir, 'checkpoint.pt'))

    def load_checkpoint(self):
        checkpoint = torch.load(os.path.join(self.checkpoint_dir, 'checkpoint.pt'))
        self.start_iteration = checkpoint['iteration']
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler'])


if __name__ == "__main__":
    main()
