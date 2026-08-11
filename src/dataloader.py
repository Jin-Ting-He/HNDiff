#%%
import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
import os
from torchvision import transforms
import glob
import random

def rotation_matrix(angle):
    rad = np.radians(angle)
    
    cos_theta = np.cos(rad)
    sin_theta = np.sin(rad)
    rot_matrix = np.array([[cos_theta, -sin_theta],
                           [sin_theta, cos_theta]])
    
    return rot_matrix

class RandomRotate(object):
    def __call__(self, data):
        dirct = random.randint(0, 3)
        for key in data.keys():
            if key != 'flow':
                data[key] = np.rot90(data[key], dirct).copy()
            else:
                vectors = data[key][:, : ,:2].copy()
                
                vectors_origin_shape = vectors.shape
                vectors = vectors.reshape((-1, 2))
                rot_matrix = rotation_matrix(90 * dirct)
                
                rotated_vectors = (rot_matrix@vectors.T).T
                rotated_vectors = rotated_vectors.reshape(vectors_origin_shape)
                
                data[key][:, :, :2] = rotated_vectors
                
        return data

class RandomFlip(object):
    def __call__(self, data):
        if random.randint(0, 1) == 1:
            for key in data.keys():
                if key != 'flow':
                    data[key] = np.fliplr(data[key]).copy()
                else:
                    data[key][:, :, 0] = -data[key][:, :, 0]

        if random.randint(0, 1) == 1:
            for key in data.keys():
                if key != 'flow':
                    data[key] = np.flipud(data[key]).copy()
                else:
                    data[key][:, :, 1] = -data[key][:, :, 1]   
        return data

class ResizeHalf(object):
    def __init__(self):
        super(ResizeHalf, self).__init__()

    def __call__(self, data):
        for key in data.keys():
            H, W, C = data[key].shape
            # 使用 cv2 將每張圖 resize 成原來的一半大小
            data[key] = cv2.resize(data[key], (W // 2, H // 2), interpolation=cv2.INTER_LINEAR)

        return data

class RandomCrop(object):
    def __init__(self, Hsize, Wsize):
        super(RandomCrop, self).__init__()
        self.Hsize = Hsize
        self.Wsize = Wsize

    def __call__(self, data):
        H, W, C = np.shape(list(data.values())[0])
        h, w = self.Hsize, self.Wsize

        top = random.randint(0, H - h)
        left = random.randint(0, W - w)
        for key in data.keys():
            data[key] = data[key][top:top + h, left:left + w].copy()

        return data

class Normalize(object):
    def __init__(self, ZeroToOne=False):
        super(Normalize, self).__init__()
        self.ZeroToOne = ZeroToOne
        self.num = 0 if ZeroToOne else 0.5

    def __call__(self, data):
        for key in data.keys():
            if key != 'flow':
                data[key] = ((data[key] / 255) - self.num).copy()
        return data

class ToTensor(object):
    def __call__(self, data):
        for key in data.keys():
            data[key] = torch.from_numpy(data[key].transpose((2, 0, 1))).clone()
        return data

class DehazeLoaderOTS(Dataset):
    def __init__(self, data_path=None, mode="train", crop_size=None, ZeroToOne=False, video_generate_path=None):
        """generate_path can be str or list"""
        assert data_path or generate_path or video_generate_path, "must have one dataset path !"
        self.haze_list = []
        self.clean_list = []
        self.crop_size = crop_size
        if self.crop_size:
            self.transform = transforms.Compose([RandomCrop(crop_size[0], crop_size[1]), RandomFlip(), RandomRotate(), Normalize(ZeroToOne), ToTensor()])
        else:
            self.transform = transforms.Compose([Normalize(ZeroToOne), ToTensor()])

        if data_path:
            self.haze_list.extend(sorted(glob.glob(os.path.join(data_path, mode, 'hazy', "*.jpg"))))
        
        print(len(self.haze_list))
    def __len__(self):
        return len(self.haze_list)

    def __getitem__(self, idx):
        if self.crop_size:
            haze = cv2.imread(self.haze_list[idx]).astype(np.float32)
            haze = cv2.cvtColor(haze, cv2.COLOR_BGR2RGB)
            clean_path = self.haze_list[idx].split('_')[0]+'.jpg'
            clean_path = clean_path.replace('hazy', 'gt')
            clean = cv2.imread(clean_path).astype(np.float32)
            clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
        else:
            haze = cv2.imread(self.haze_list[idx]).astype(np.float32)
            haze = cv2.cvtColor(haze, cv2.COLOR_BGR2RGB)
            clean_path = self.haze_list[idx].split('_')[0]+'.png'
            clean_path = clean_path.replace('hazy', 'gt')
            clean = cv2.imread(clean_path).astype(np.float32)
            clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)

        sample = {'haze': haze,
                  'clean': clean}

        if self.transform:
            sample = self.transform(sample)

        return sample
    
    def get_path(self, idx):
        return {'haze_path': self.haze_list[idx]}


class DehazeLoaderBeDDE(Dataset):
    def __init__(self, data_path=None, mode="train", crop_size=None, ZeroToOne=False, video_generate_path=None):
        """generate_path can be str or list"""
        assert data_path or generate_path or video_generate_path, "must have one dataset path !"
        self.haze_list = []
        self.clean_list = []

        if crop_size:
            self.transform = transforms.Compose([RandomCrop(crop_size[0], crop_size[1]), RandomFlip(), RandomRotate(), Normalize(ZeroToOne), ToTensor()])
        else:
            self.transform = transforms.Compose([Normalize(ZeroToOne), ToTensor()])

        if data_path:
            self.haze_list.extend(sorted(glob.glob(os.path.join(data_path, 'fog', "*.png"))))
        
        print(len(self.haze_list))
        
    def __len__(self):
        return len(self.haze_list)

    def __getitem__(self, idx):
        haze = cv2.imread(self.haze_list[idx]).astype(np.float32)
        haze = cv2.cvtColor(haze, cv2.COLOR_BGR2RGB)

        sample = {'haze': haze}

        if self.transform:
            sample = self.transform(sample)

        return sample

    def get_path(self, idx):
        return {'haze_path': self.haze_list[idx]}

class DehazeLoaderRTTS(Dataset):
    def __init__(self, data_path=None, mode="train", crop_size=None, ZeroToOne=False, video_generate_path=None):
        """generate_path can be str or list"""
        assert data_path or generate_path or video_generate_path, "must have one dataset path !"
        self.haze_list = []
        self.clean_list = []

        if crop_size:
            self.transform = transforms.Compose([RandomCrop(crop_size[0], crop_size[1]), RandomFlip(), RandomRotate(), Normalize(ZeroToOne), ToTensor()])
        else:
            self.transform = transforms.Compose([Normalize(ZeroToOne), ToTensor()])

        if data_path:
            self.haze_list.extend(sorted(glob.glob(os.path.join(data_path, mode, 'hazy', "*.png"))))
        
        print(len(self.haze_list))
        
    def __len__(self):
        return len(self.haze_list)

    def __getitem__(self, idx):
        haze = cv2.imread(self.haze_list[idx]).astype(np.float32)
        haze = cv2.cvtColor(haze, cv2.COLOR_BGR2RGB)

        sample = {'haze': haze}

        if self.transform:
            sample = self.transform(sample)

        return sample

    def get_path(self, idx):
        return {'haze_path': self.haze_list[idx]}

class DehazeLoaderITS(Dataset):
    def __init__(self, data_path=None, mode="train", crop_size=None, ZeroToOne=False, video_generate_path=None):
        """generate_path can be str or list"""
        assert data_path or generate_path or video_generate_path, "must have one dataset path !"
        self.haze_list = []
        self.clean_list = []

        if crop_size:
            self.transform = transforms.Compose([RandomCrop(crop_size[0], crop_size[1]), RandomFlip(), RandomRotate(), Normalize(ZeroToOne), ToTensor()])
        else:
            self.transform = transforms.Compose([Normalize(ZeroToOne), ToTensor()])

        if data_path:
            self.haze_list.extend(sorted(glob.glob(os.path.join(data_path, mode, 'hazy', "*.png"))))
        
        print(len(self.haze_list))
    def __len__(self):
        return len(self.haze_list)

    def __getitem__(self, idx):
        haze = cv2.imread(self.haze_list[idx]).astype(np.float32)
        haze = cv2.cvtColor(haze, cv2.COLOR_BGR2RGB)
        clean_path = self.haze_list[idx].split('_')[0]+'.png'
        clean_path = clean_path.replace('hazy', 'gt')
        clean = cv2.imread(clean_path).astype(np.float32)
        clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)

        sample = {'haze': haze,
                  'clean': clean}

        if self.transform:
            sample = self.transform(sample)

        return sample
    
    def get_path(self, idx):
        return {'haze_path': self.haze_list[idx]}

class DehazeLoaderIHAZE(Dataset):
    def __init__(self, data_path=None, mode="train", crop_size=None, ZeroToOne=False, video_generate_path=None):
        """generate_path can be str or list"""
        assert data_path or generate_path or video_generate_path, "must have one dataset path !"
        self.haze_list = []
        self.clean_list = []

        if crop_size:
            self.transform = transforms.Compose([RandomCrop(crop_size[0], crop_size[1]), RandomFlip(), RandomRotate(), Normalize(ZeroToOne), ToTensor()])
        else:
            self.transform = transforms.Compose([Normalize(ZeroToOne), ToTensor()])

        if data_path:
            self.haze_list.extend(sorted(glob.glob(os.path.join(data_path, mode, 'hazy', "*.png"))))
        
        print(len(self.haze_list))
    def __len__(self):
        return len(self.haze_list)

    def __getitem__(self, idx):
        haze = cv2.imread(self.haze_list[idx]).astype(np.float32)
        haze = cv2.cvtColor(haze, cv2.COLOR_BGR2RGB)
        clean_path = self.haze_list[idx].split('_')[0]+'.png'
        clean_path = clean_path.replace('hazy', 'clean')
        clean = cv2.imread(clean_path).astype(np.float32)
        clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
        sample = {'haze': haze,
                  'clean': clean}

        if self.transform:
            sample = self.transform(sample)

        return sample
    
    def get_path(self, idx):
        return {'haze_path': self.haze_list[idx]}

class DehazeLoaderOHAZE(Dataset):
    def __init__(self, data_path=None, mode="train", crop_size=None, ZeroToOne=False, video_generate_path=None):
        """generate_path can be str or list"""
        assert data_path or generate_path or video_generate_path, "must have one dataset path !"
        self.haze_list = []
        self.clean_list = []

        if crop_size:
            self.transform = transforms.Compose([RandomCrop(crop_size[0], crop_size[1]), RandomFlip(), RandomRotate(), Normalize(ZeroToOne), ToTensor()])
        else:
            self.transform = transforms.Compose([ResizeHalf(), Normalize(ZeroToOne), ToTensor()])

        if data_path:
            self.haze_list.extend(sorted(glob.glob(os.path.join(data_path, mode, 'hazy', "*.png"))))
            self.clean_list.extend(sorted(glob.glob(os.path.join(data_path, mode, 'clean', "*.png"))))
            self.haze_list.extend(sorted(glob.glob(os.path.join(data_path, mode, 'hazy', "*.jpg"))))
            self.clean_list.extend(sorted(glob.glob(os.path.join(data_path, mode, 'clean', "*.jpg"))))
        
        assert len(self.clean_list) == len(self.haze_list), "Missmatched Length!"

    def __len__(self):
        return len(self.clean_list)

    def __getitem__(self, idx):
        haze = cv2.imread(self.haze_list[idx]).astype(np.float32)
        haze = cv2.cvtColor(haze, cv2.COLOR_BGR2RGB)
        clean = cv2.imread(self.clean_list[idx]).astype(np.float32)
        clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
        sample = {'haze': haze,
                  'clean': clean}

        if self.transform:
            sample = self.transform(sample)
        # print(sample['clean'].shape, sample['haze'].shape)
        return sample

class DehazeLoader(Dataset):
    def __init__(self, data_path=None, mode="train", crop_size=None, ZeroToOne=False, video_generate_path=None):
        """generate_path can be str or list"""
        assert data_path or generate_path or video_generate_path, "must have one dataset path !"
        self.haze_list = []
        self.clean_list = []

        if crop_size:
            self.transform = transforms.Compose([RandomCrop(crop_size[0], crop_size[1]), RandomFlip(), RandomRotate(), Normalize(ZeroToOne), ToTensor()])
        else:
            self.transform = transforms.Compose([Normalize(ZeroToOne), ToTensor()])

        if data_path:
            self.haze_list.extend(sorted(glob.glob(os.path.join(data_path, mode, 'hazy', "*.png"))))
            self.clean_list.extend(sorted(glob.glob(os.path.join(data_path, mode, 'clean', "*.png"))))
            self.haze_list.extend(sorted(glob.glob(os.path.join(data_path, mode, 'hazy', "*.jpg"))))
            self.clean_list.extend(sorted(glob.glob(os.path.join(data_path, mode, 'clean', "*.jpg"))))
        
        assert len(self.clean_list) == len(self.haze_list), "Missmatched Length!"

    def __len__(self):
        return len(self.clean_list)

    def __getitem__(self, idx):
        haze = cv2.imread(self.haze_list[idx]).astype(np.float32)
        haze = cv2.cvtColor(haze, cv2.COLOR_BGR2RGB)
        clean = cv2.imread(self.clean_list[idx]).astype(np.float32)
        clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)

        sample = {'haze': haze,
                  'clean': clean}

        if self.transform:
            sample = self.transform(sample)
        # print(sample['clean'].shape, sample['haze'].shape)
        return sample
    
class Test_Loader_DDP(Dataset):
    def __init__(self, data_path=None, crop_size=None, ZeroToOne=False):
        assert data_path , "must have one dataset path !"
        self.blur_list = []
        self.sharp_list = []
        self.is_sharp_dir = os.path.isdir(os.path.join(data_path, "target"))

        if crop_size:
            self.transform = transforms.Compose([RandomCrop(crop_size, crop_size), Normalize(ZeroToOne), ToTensor()])
        else:
            self.transform = transforms.Compose([Normalize(ZeroToOne), ToTensor()])

        if data_path:
            self.blur_list.extend(sorted(glob.glob(os.path.join(data_path, "input", '*.png'))))
            if self.is_sharp_dir:
                self.sharp_list.extend(sorted(glob.glob(os.path.join(data_path, "target", '*.png'))))
        
        if self.is_sharp_dir:
            assert len(self.sharp_list) == len(self.blur_list), "Missmatched Length!"

    def __len__(self):
        return len(self.blur_list)

    def __getitem__(self, idx):
        blur = cv2.imread(self.blur_list[idx]).astype(np.float32)
        blur = cv2.cvtColor(blur, cv2.COLOR_BGR2RGB)
        if self.is_sharp_dir:
            sharp = cv2.imread(self.sharp_list[idx]).astype(np.float32)
            sharp = cv2.cvtColor(sharp, cv2.COLOR_BGR2RGB)

            sample = {'blur': blur,
                    'sharp': sharp}
        else:
            sample = {'blur': blur}

        if self.transform:
            sample = self.transform(sample)

        sample['name'] = self.blur_list[idx].split('/')[-1]
        return sample
    
    def get_path(self, idx):
        if self.is_sharp_dir:
            return {'blur_path': self.blur_list[idx], 'sharp_path': self.sharp_list[idx]}
        else:
            return {'blur_path': self.blur_list[idx]}
           
class Test_Loader(Dataset):
    def __init__(self, data_path=None, crop_size=None, ZeroToOne=False):
        assert data_path , "must have one dataset path !"
        self.haze_list = []
        self.clean_list = []
        self.is_sharp_dir = os.path.isdir(os.path.join(data_path, "clean"))
        if crop_size:
            self.transform = transforms.Compose([RandomCrop(crop_size, crop_size), Normalize(ZeroToOne), ToTensor()])
        else:
            self.transform = transforms.Compose([Normalize(ZeroToOne), ToTensor()])

        if data_path:
            self.haze_list.extend(sorted(glob.glob(os.path.join(data_path, "hazy", '*.png'))))
            if self.is_sharp_dir:
                self.clean_list.extend(sorted(glob.glob(os.path.join(data_path, "clean", '*.png'))))
            self.haze_list.extend(sorted(glob.glob(os.path.join(data_path, 'hazy', "*.jpg"))))
            self.clean_list.extend(sorted(glob.glob(os.path.join(data_path, 'clean', "*.jpg"))))
        
        if self.is_sharp_dir:
            assert len(self.clean_list) == len(self.haze_list), "Missmatched Length!"

    def __len__(self):
        return len(self.haze_list)

    def __getitem__(self, idx):
        blur = cv2.imread(self.haze_list[idx]).astype(np.float32)
        blur = cv2.cvtColor(blur, cv2.COLOR_BGR2RGB)
        # print(blur.shape)
        #blur = cv2.resize(blur, (1600, 1200), interpolation=cv2.INTER_LINEAR)
        if self.is_sharp_dir:
            sharp = cv2.imread(self.clean_list[idx]).astype(np.float32)
            sharp = cv2.cvtColor(sharp, cv2.COLOR_BGR2RGB)
            #sharp = cv2.resize(sharp, (1600, 1200), interpolation=cv2.INTER_LINEAR)
            sample = {'haze': blur,
                    'clean': sharp}
        else:
            sample = {'haze': blur}

        if self.transform:
            sample = self.transform(sample)

        return sample
    
    def get_path(self, idx):
        if self.is_sharp_dir:
            return {'haze_path': self.haze_list[idx], 'clean_path': self.clean_list[idx]}
        else:
            return {'haze_path': self.haze_list[idx]}

def get_image(path):
    transform = transforms.Compose([Normalize(), ToTensor()])
    image = cv2.imread(path).astype(np.float32)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    sample = {'image': image}
    sample = transform(sample)

    return sample['image']

if __name__ == "__main__":
    dataloader = Flow_Loader(
        data_path='./dataset/GOPRO_Large',
        flow_path= './dataset/GOPRO_flow',
        mode="train",
        crop_size=128,
        flow_norm=True
        )
    
    print(dataloader.sharp_list[-10:])
    print(dataloader.blur_list[-10:])
    print(len(dataloader))
#%%

