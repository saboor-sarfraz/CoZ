import os
import glob
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as F
from train_utils.realesrgan import RealESRGAN_degradation
import rasterio

class PairedSROnlineTxtDataset(torch.utils.data.Dataset):
    def __init__(self, split=None, args=None):
        super().__init__()
        self.args = args
        self.split = split
        if split == 'train':
            self.degradation = RealESRGAN_degradation(args.deg_file_path, device='cpu')
            self.crop_preproc = transforms.Compose([
                transforms.RandomCrop((512, 512)),
                transforms.RandomHorizontalFlip(),
            ])

            self.gt_list = []
            assert len(args.dataset_txt_paths_list) == len(args.dataset_prob_paths_list)
            for idx_dataset in range(len(args.dataset_txt_paths_list)):
                with open(args.dataset_txt_paths_list[idx_dataset], 'r') as f:
                    dataset_list = [line.strip() for line in f.readlines()]
                    for idx_ratio in range(args.dataset_prob_paths_list[idx_dataset]):
                        gt_length = len(self.gt_list)
                        self.gt_list += dataset_list
                        print(f'=====> append {len(self.gt_list) - gt_length} data.')

    def __len__(self):
        return len(self.gt_list)

    def __getitem__(self, idx):

        if self.split == 'train':
            # Load and preprocess TIFF image
            path = self.gt_list[idx]
            with rasterio.open(path) as src:
                img = src.read()

            # B2 B3 B4 B8 -> RGB (assuming bands 0:B2, 1:B3, 2:B4, 3:B8)
            rgb = img[[2, 1, 0]].astype(np.float32)

            rgb_vis = np.zeros_like(rgb)

            for i in range(3):
                band = rgb[i]

                p1 = np.percentile(band, 1)
                p99 = np.percentile(band, 99)

                band = np.clip(band, p1, p99)

                band = (band - p1) / (p99 - p1)

                rgb_vis[i] = band

            rgb_vis = np.transpose(rgb_vis, (1, 2, 0))  # (H, W, 3)

            # Convert to PIL Image
            gt_img = Image.fromarray((rgb_vis * 255).astype(np.uint8))
            
            gt_img = self.crop_preproc(gt_img)

            output_t, img_t = self.degradation.degrade_process(np.asarray(gt_img)/255., resize_bak=True)
            output_t, img_t = output_t.squeeze(0), img_t.squeeze(0)

            # input images scaled to -1,1
            img_t = F.normalize(img_t, mean=[0.5], std=[0.5])
            # output images scaled to -1,1
            output_t = F.normalize(output_t, mean=[0.5], std=[0.5])

            example = {}
            # example["prompt"] = caption
            example["neg_prompt"] = self.args.neg_prompt
            example["null_prompt"] = ""
            example["output_pixel_values"] = output_t
            example["conditioning_pixel_values"] = img_t

            return example
        
        else:
            # For test/validation, load without degradation
            path = self.gt_list[idx]
            with rasterio.open(path) as src:
                img = src.read()

            # B2 B3 B4 B8 -> RGB
            rgb = img[[2, 1, 0]].astype(np.float32)

            rgb_vis = np.zeros_like(rgb)

            for i in range(3):
                band = rgb[i]

                p1 = np.percentile(band, 1)
                p99 = np.percentile(band, 99)

                band = np.clip(band, p1, p99)

                band = (band - p1) / (p99 - p1)

                rgb_vis[i] = band

            rgb_vis = np.transpose(rgb_vis, (1, 2, 0))  # (H, W, 3)

            # Convert to PIL Image
            gt_img = Image.fromarray((rgb_vis * 255).astype(np.uint8))

            # No crop for test
            output_t = F.normalize(transforms.ToTensor()(gt_img), mean=[0.5], std=[0.5])
            img_t = output_t  # dummy

            example = {}
            example["neg_prompt"] = self.args.neg_prompt
            example["null_prompt"] = ""
            example["output_pixel_values"] = output_t
            example["conditioning_pixel_values"] = img_t

            return example
    
class TextualInversionDataset(torch.utils.data.Dataset):
    def __init__(self, split=None, args=None):
        super().__init__()
        self.args = args
        self.split = split
        if split == 'train':
            if args.deg_type == 'esrgan':
                self.degradation = RealESRGAN_degradation(args.deg_file_path, device='cpu')
            
            self.crop_preproc = transforms.Compose([
                transforms.RandomCrop((512, 512)),
                transforms.RandomHorizontalFlip(),
            ])

            self.gt_list = []
            assert len(args.dataset_txt_paths_list) == len(args.dataset_prob_paths_list)
            for idx_dataset in range(len(args.dataset_txt_paths_list)):
                with open(args.dataset_txt_paths_list[idx_dataset], 'r') as f:
                    dataset_list = [line.strip() for line in f.readlines()]
                    for idx_ratio in range(args.dataset_prob_paths_list[idx_dataset]):
                        gt_length = len(self.gt_list)
                        self.gt_list += dataset_list
                        print(f'=====> append {len(self.gt_list) - gt_length} data.')

    def __len__(self):
        return len(self.gt_list)

    def __getitem__(self, idx):

        if self.split == 'train':
            gt_img = Image.open(self.gt_list[idx]).convert('RGB')
            gt_img = self.crop_preproc(gt_img)

            if self.args.deg_type == 'esrgan':
                output_t, img_t = self.degradation.degrade_process(np.asarray(gt_img)/255., resize_bak=True)
                output_t, img_t = output_t.squeeze(0), img_t.squeeze(0)
            elif self.args.deg_type == 'bicubic':
                # Bicubic downsampling degradation.
                new_size = (gt_img.width // self.args.scale_factor, gt_img.height // self.args.scale_factor)
                lr_img = gt_img.resize(new_size, resample=Image.BICUBIC)
                lr_img = lr_img.resize(gt_img.size, resample=Image.BICUBIC)
                to_tensor = transforms.ToTensor()
                img_t = to_tensor(lr_img)    # degraded input image
                output_t = to_tensor(gt_img) # ground truth image

            # Scale images to [-1, 1]
            img_t = F.normalize(img_t, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            output_t = F.normalize(output_t, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

            return img_t, output_t