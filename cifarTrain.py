import argparse
import datetime
import os
import shutil
from tkinter import N
from turtle import color

import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms

from torch.cuda.amp import autocast as autocast, GradScaler
from autoaugment import CIFAR10Policy, Cutout
from datasets.imbalanced_cifar import *
from networks import resnet32
from utils import *
import logging

# data transform settings
normalize = transforms.Normalize(
    (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
data_transforms = {
    'base_train': transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize
    ]),
    # augmentation adopted in balanced meta softmax & NCL
    'advanced_train': transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        CIFAR10Policy(),
        transforms.ToTensor(),
        Cutout(n_holes=1, length=16),
        normalize
    ]),
    'test': transforms.Compose([
        transforms.ToTensor(),
        normalize
    ])
}

parser = argparse.ArgumentParser(description='PyTorch CIFAR-LT Training')
parser.add_argument('--outf', default='./outputs/', help='folder to output images and model checkpoints')
parser.add_argument('--pre_epoch', default=0, help='epoch for pre-training')
parser.add_argument('--epochs', default=400, help='epoch for augmented training')
parser.add_argument('--batch_size', default=128)
parser.add_argument('--learning_rate', default=0.05)
parser.add_argument('--seed', default=0, help='keep all seeds fixed')
parser.add_argument('--re_train', default=True, help='implement cRT')
parser.add_argument('--cornerstone', default=270)
parser.add_argument('--num_exps', default=3, help='exps')
parser.add_argument('-e',
                    '--evaluate',
                    dest='evaluate',
                    action='store_true',
                    help='evaluate model on validation set')
parser.add_argument('-p',
                    '--print-freq',
                    default=100,
                    type=int,
                    metavar='N',
                    help='print frequency (default: 10)')
args = parser.parse_args()



def setup_logging(epochs, num_exps):
    
    log_filename = f"./outputs/cifar100_IF100_epochs{epochs}_exps{num_exps}.log"
    
    
    if not os.path.exists('./outputs/'):
        os.makedirs('./outputs/')
    
   
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename, mode='w'),  
            logging.StreamHandler()  
        ]
    )
    return logging.getLogger()

class ClassAccuracyTracker:
    def __init__(self, num_classes=100):
        self.num_classes = num_classes
        self.correct_counts = torch.zeros(num_classes)
        self.total_counts = torch.zeros(num_classes)
        self.accuracy_history = torch.zeros(num_classes)
        
    def update(self, predictions, targets):
        with torch.no_grad():
            for cls in range(self.num_classes):
                cls_mask = (targets == cls)
                if cls_mask.sum() > 0:
                    cls_correct = (predictions[cls_mask] == cls).sum().item()
                    self.correct_counts[cls] += cls_correct
                    self.total_counts[cls] += cls_mask.sum().item()
                    
            valid_mask = self.total_counts > 0
            if valid_mask.any():
                current_acc = self.correct_counts / torch.clamp(self.total_counts, min=1)
                self.accuracy_history[valid_mask] = (
                    0.1 * current_acc[valid_mask] + 0.9 * self.accuracy_history[valid_mask]
                )
    
    def get_weights(self):
        error_rates = 1.0 - self.accuracy_history + 1e-8
        weights = torch.sqrt(error_rates)
        weights = weights / weights.sum() * self.num_classes
        return weights

def main():
    logger = setup_logging(args.epochs, args.num_exps)
    
    accuracy_tracker = ClassAccuracyTracker(num_classes=100)
    
    if not os.path.exists(args.outf):
        os.makedirs(args.outf)
        logger.info(f"Created output directory: {args.outf}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    set_seed(args.seed)

    # imbalance distribution
    num = np.array([int(np.floor(500 * (0.01 ** (i / (100 - 1.0))))) for i in range(100)])
    args.label_dis = num
    logger.info("Imbalance distribution set")

    train_set = IMBALANCECIFAR100(root='./datasets/data', imb_factor=0.01,
                                  rand_number=0, train=True, transform=data_transforms['advanced_train'])
    train_loader = torch.utils.data.DataLoader(train_set,
                                               batch_size=args.batch_size,
                                               shuffle=True,
                                               num_workers=16)
    test_set = datasets.CIFAR100(
        root='./datasets/data', train=False, download=True, transform=data_transforms['test'])
    test_loader = torch.utils.data.DataLoader(test_set,
                                              batch_size=args.batch_size,
                                              shuffle=True,
                                              num_workers=16)
    
    logger.info('size of testset_data:{}'.format(test_set.__len__()))
    best_acc1 = .0

    model = resnet32(num_classes=100, use_norm=True, num_exps=args.num_exps).to(device)
    logger.info(f"Model initialized with {args.num_exps} experts")

    optimizer = optim.SGD(
        model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=5e-4)
    
    scheduler = CosineAnnealingLRWarmup(
        optimizer=optimizer,
        T_max=args.epochs,
        eta_min=0.0,
        warmup_epochs=5,
        base_lr=args.learning_rate,
        warmup_lr=0.15
    )

    criterion = nn.CrossEntropyLoss().cuda()

    if args.evaluate:
        logger.info("Starting evaluation mode")
        validate(test_loader, model, criterion, 269, args)
        return

    logger.info("Starting training")
    scaler = GradScaler()

    for epoch in range(0, args.epochs):
        logger.info(f"Epoch {epoch}/{args.epochs}")

        class_weights = accuracy_tracker.get_weights()
        logger.info(f"Class weights range: {class_weights.min():.3f} - {class_weights.max():.3f}")
        
        args.class_weights = class_weights.cuda()
        
        
        # train for one epoch
        train(train_loader, model, scaler, optimizer, epoch, accuracy_tracker, args)

        acc1 = validate(test_loader, model, criterion, epoch, args)


        scheduler.step()

        is_best = acc1 > best_acc1
        best_acc1 = max(acc1, best_acc1)
        
        logger.info(f"Epoch {epoch}: Acc@1 = {acc1:.3f}, Best Acc@1 = {best_acc1:.3f}")


        save_checkpoint(
            {
                'epoch': epoch + 1,
                'architecture': "resnet32",
                'state_dict': model.state_dict(),
                'best_acc1': best_acc1,
            }, is_best, feat=False, epochs=args.epochs)
    
    logger.info("Training Finished, TotalEPOCH=%d" % args.epochs)


def mix_outputs(outputs, labels, balance=False, label_dis=None, class_weights=None, epoch=0):
    logits_rank = outputs[0].unsqueeze(1)
    for i in range(len(outputs) - 1):
        logits_rank = torch.cat(
            (logits_rank, outputs[i+1].unsqueeze(1)), dim=1)

    max_tea, max_idx = torch.max(logits_rank, dim=1)
    min_tea, min_idx = torch.min(logits_rank, dim=1)

    non_target_labels = torch.ones_like(labels) - labels
    non_target_mask = non_target_labels.bool()

    avg_logits = torch.sum(logits_rank, dim=1) / len(outputs)
    non_target_logits = (-30 * labels) + avg_logits * non_target_labels

    target_logits = torch.sum(avg_logits * labels, dim=1, keepdim=True)
    hard_negative_mask = (avg_logits > target_logits) & non_target_mask

    has_hard_negatives = torch.any(hard_negative_mask, dim=1)


    label_dis = torch.tensor(
        label_dis, dtype=torch.float, requires_grad=False).cuda()
    label_dis = label_dis.unsqueeze(0).expand(labels.shape[0], -1)

    para = [1, 0.9, 1.1]

    loss = 0.0
    if balance == True:
        for i in range(len(outputs)):
            loss += soft_entropy(outputs[i] + label_dis.log(), labels)
    else:
        for i in range(len(outputs)):
            loss += soft_entropy(outputs[i] + (torch.pow(label_dis, para[i])).log(), labels)

            if torch.any(has_hard_negatives):
                teacher_logits = torch.zeros_like(avg_logits)
                non_hard_mask = ~hard_negative_mask
                teacher_logits[non_hard_mask] = avg_logits[non_hard_mask]

                negative_mask = non_target_mask
                negative_avg = torch.sum(avg_logits * negative_mask, dim=1, keepdim=True) / torch.sum(negative_mask, dim=1, keepdim=True)
                negative_avg_expanded = negative_avg.expand_as(teacher_logits)
                teacher_logits[hard_negative_mask] = negative_avg_expanded[hard_negative_mask]
                teacher_logits = teacher_logits * (1 - labels) + (-30.0) * labels


                student_logits = outputs[i].clone()
                target_min_value = -30.0  
                student_logits = student_logits * (1 - labels) + target_min_value * labels


                hard_negative_loss = F.kl_div(
                    F.log_softmax(student_logits[has_hard_negatives], dim=1),
                    F.softmax(teacher_logits[has_hard_negatives], dim=1),
                    reduction='batchmean'
                )
                

                suppression_weight = 0.02
                loss += suppression_weight * hard_negative_loss


            # mutual distillation loss with historical accuracy weighting
            pred_i = torch.argmax(outputs[i], dim=1)
            true_labels = torch.argmax(labels, dim=1)
            correct_i = (pred_i == true_labels)
            _, bt = outputs[i].shape

            for j in range(len(outputs)):
                if i != j:
                    if correct_i.any():
                        mask = correct_i.float().unsqueeze(1)
                        

                        if class_weights is not None:
                            sample_weights = class_weights[true_labels].unsqueeze(1)
                        else:

                            sample_weights = torch.ones_like(true_labels).unsqueeze(1).float()
                        
                        kl_loss = F.kl_div(F.log_softmax(outputs[j]),
                                        F.softmax(outputs[i]), reduction='none')
                        kl_loss = torch.sum(kl_loss, dim=1)/bt
                        
                        weighted_kl_loss = kl_loss * sample_weights.squeeze() * mask.squeeze()
                        
                        if weighted_kl_loss.sum() > 0:
                            loss += weighted_kl_loss.sum() / mask.sum()

    avg_output = sum(outputs) / len(outputs)
    return loss, avg_output


def train(train_loader, model, scaler, optimizer, epoch,accuracy_tracker, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    progress = ProgressMeter(len(train_loader),
                             [batch_time, data_time, losses, top1, top5],
                             prefix="Epoch: [{}]".format(epoch))

    # switch to train mode
    model.train()

    end = time.time()
    # worst_case_per_round = None
    for i, (images, target) in enumerate(train_loader):
        # measure data loading time
        data_time.update(time.time() - end)

        images = images.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)

        optimizer.zero_grad()

        
        # compute output
        with autocast():
            outputs = model(images, crt=False)  
            loss, output = mix_outputs(outputs=outputs, labels=target, balance=False, label_dis=args.label_dis, 
                class_weights=args.class_weights, epoch=epoch)
        
        

        _, predictions = torch.max(output, 1)
        _, true_labels = torch.max(target, 1)

        accuracy_tracker.update(predictions.cpu(), true_labels.cpu())
        _, target = torch.max(target.data, 1)

        # measure accuracy and record loss
        acc1, acc5 = accuracy(output, target, topk=(1, 5))

        losses.update(loss.item(), images.size(0))
        top1.update(acc1.item(), images.size(0))
        top5.update(acc5.item(), images.size(0))

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i)

def validate(val_loader, model, criterion, epoch, args):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')


    expert_top1 = [AverageMeter(f'Expert{i}_Acc@1', ':6.2f') for i in range(3)]
    expert_top5 = [AverageMeter(f'Expert{i}_Acc@5', ':6.2f') for i in range(3)]

    progress = ProgressMeter(len(val_loader), [batch_time, losses, top1, top5],
                             prefix='Test: ')

    # switch to evaluate mode
    model.eval()

    with torch.no_grad():
        end = time.time()
        for i, (images, target) in enumerate(val_loader):
            images = images.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)


            outputs = model(images, crt=False)
            output = sum(outputs) / len(outputs)

            loss = criterion(output, target)

            # measure accuracy and record loss
            acc1, acc5 = accuracy(output, target, topk=(1, 5))

            losses.update(loss.item(), images.size(0))
            top1.update(acc1.item(), images.size(0))
            top5.update(acc5.item(), images.size(0))

            # measure accuracy for each expert
            for expert_idx in range(len(outputs)):
                expert_acc1, expert_acc5 = accuracy(outputs[expert_idx], target, topk=(1, 5))
                expert_top1[expert_idx].update(expert_acc1.item(), images.size(0))
                expert_top5[expert_idx].update(expert_acc5.item(), images.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0:
                progress.display(i)


        expert_messages = []
        for expert_idx in range(len(outputs)):
            expert_messages.append(f'Expert{expert_idx}: Acc@1 {expert_top1[expert_idx].avg:.3f} Acc@5 {expert_top5[expert_idx].avg:.3f}')
        

        log_message = ' * Fused Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}'.format(top1=top1, top5=top5)
        logging.info(log_message)
        

        for expert_msg in expert_messages:
            logging.info(f' * {expert_msg}')
        

        logging.info(' * Expert Types: Expert0 (Middle) | Expert1 (Head) | Expert2 (Tail)')
        
    return top1.avg



def save_checkpoint(state, is_best, feat, epochs, filename='cifar100_if100_demo'):

    if not os.path.exists('./outputs/'):
        os.makedirs('./outputs/')
    

    base_filename = f"cifar100_IF100_epochs{epochs}_exps{args.num_exps}_bsce"
    

    torch.save(state, f'./outputs/ckp_{base_filename}.pth.tar')
    if is_best:
        shutil.copyfile(f'./outputs/ckp_{base_filename}.pth.tar',
                        f'./outputs/{base_filename}.pth.tar')



class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        log_message = '\t'.join(entries)
        logging.info(log_message)  # 使用logging替代print

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


def accuracy(output, target, topk=(1, )):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].contiguous(
            ).view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


if __name__ == '__main__':
    clock_start = datetime.datetime.now()
    main()
    clock_end = datetime.datetime.now()
    training_time = clock_end - clock_start
    logging.info(f"Total training time: {training_time}")
