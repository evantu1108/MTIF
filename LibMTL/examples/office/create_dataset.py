from torch.utils.data import DataLoader, Dataset, Subset
import os
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from LibMTL.LibMTL.utils import get_root_dir

class office_Dataset(Dataset):
    def __init__(
        self,
        dataset,
        root_path,
        task,
        mode,
        mask=None,
        corrupt_ratio=0.0,
        num_classes=None,
        seed=0,
        task_index=0,
    ):
        self.transform = transforms.Compose([
                        transforms.Resize((224, 224)),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225]),
                        ])
        f = open(os.path.join(get_root_dir(), 'examples/office', 'data_txt/{}/{}_{}.txt'.format(dataset, task, mode)), 'r')
        raw_img_list = f.readlines()
        f.close()
        self.samples = []
        for line in raw_img_list:
            img_path, label = line.strip().split(' ')
            self.samples.append([img_path, int(label)])
        if mode == 'train' and corrupt_ratio > 0:
            if num_classes is None:
                raise ValueError("num_classes is required when corrupt_ratio > 0")
            generator = torch.Generator()
            generator.manual_seed(int(seed) + 9973 * int(task_index))
            num_corrupt = int(len(self.samples) * corrupt_ratio)
            corrupt_indices = torch.randperm(len(self.samples), generator=generator)[:num_corrupt].tolist()
            for idx in corrupt_indices:
                current_label = self.samples[idx][1]
                new_label = torch.randint(num_classes - 1, (1,), generator=generator).item()
                if new_label >= current_label:
                    new_label += 1
                self.samples[idx][1] = new_label
        self.root_path = root_path
    def __getitem__(self, i):
        img_path, y = self.samples[i]
        img = Image.open(os.path.join(self.root_path, img_path)).convert('RGB')
        return self.transform(img), y
        
    def __len__(self):
        return len(self.samples)
    
def office_dataloader(
    dataset,
    batchsize,
    root_path,
    mask=None,
    shuffle=True,
    corrupt_ratio=0.0,
    num_classes=None,
    seed=0,
):
    if dataset == 'office-31':
        tasks = ['amazon', 'dslr', 'webcam']

    elif dataset == 'office-home':
        tasks = ['Art', 'Clipart', 'Product', 'Real_World']
    data_loader = {}
    iter_data_loader = {}
    
    for mode in ['train', 'val', 'test']:
        data_loader[mode] = {}
        iter_data_loader[mode] = {}
        for k, d in enumerate(tasks):
            drop_last = False
            # txt_dataset = Subset(office_Dataset(dataset, root_path, d, mode), indices)
            tmp_dataset = office_Dataset(
                dataset,
                root_path,
                d,
                mode,
                corrupt_ratio=corrupt_ratio,
                num_classes=num_classes,
                seed=seed,
                task_index=k,
            )
            if mask is not None and mode == 'train':
                indices = mask[k].nonzero(as_tuple=True)[0].tolist()
                tmp_dataset = Subset(tmp_dataset, indices)
            print(f"len of {d} {mode} is {len(tmp_dataset)}")
            g = torch.Generator()
            g.manual_seed(42)
            data_loader[mode][d] = DataLoader(tmp_dataset,
                                              pin_memory=True, 
                                              num_workers=4,
                                              batch_size=batchsize, 
                                              shuffle=shuffle if mode == 'train' else False,
                                              drop_last=drop_last,
                                              generator=g)
            # iter_data_loader[d][mode] = iter(data_loader[d][mode])
    return data_loader['train'], data_loader['val'], data_loader['test']
