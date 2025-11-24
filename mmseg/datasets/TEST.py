import unittest
import os
import numpy as np
from .UAV import CrackDataset  # 假设 UAV 是你定义的数据集类


class TestUAVDataset(unittest.TestCase):

    def setUp(self):
        # 在每个测试之前执行的代码，可以设置数据集路径
        self.dataset_path = '/home/pc/桌面/ruii/mmsegmentation-main/UAV-Crack-dataset'  # 请根据你的情况调整路径
        self.dataset = CrackDataset(dataset_path=self.dataset_path)

    def test_data_loading(self):
        """
      测试数据集是否成功加载，确保 data_list 不为空。
      """
        data_list = self.dataset.load_data()  # 假设你有一个 load_data 方法来加载数据
        print(f"Data list length: {len(data_list)}")
        self.assertGreater(len(data_list), 0, "Data list is empty, no data loaded.")

    def test_data_paths(self):
        """
      测试数据集路径是否存在，并且包含有效的图像和标签文件。
      """
        if not os.path.exists(self.dataset_path):
            self.fail(f"Dataset path {self.dataset_path} does not exist.")

        # 假设你的数据集有一个 `images` 文件夹和 `labels` 文件夹
        image_path = os.path.join(self.dataset_path, 'images')
        label_path = os.path.join(self.dataset_path, 'labels')

        # 确保图像文件夹和标签文件夹都存在
        self.assertTrue(os.path.exists(image_path), "Image folder does not exist.")
        self.assertTrue(os.path.exists(label_path), "Label folder does not exist.")

        # 测试是否有文件
        image_files = os.listdir(image_path)
        label_files = os.listdir(label_path)

        self.assertGreater(len(image_files), 0, "No images found in the dataset.")
        self.assertGreater(len(label_files), 0, "No labels found in the dataset.")

        # 测试是否所有图像文件都有对应的标签文件
        for image_file in image_files:
            label_file = image_file.replace('.jpg', '.png')  # 假设图像是 jpg，标签是 png
            self.assertIn(label_file, label_files, f"No label file for {image_file}.")

    def test_data_format(self):
        """
      测试图像和标签的格式是否正确
      """
        data_list = self.dataset.load_data()

        for data in data_list:
            image, label = data['image'], data['label']

            # 检查图像格式，假设你希望图像是 numpy 数组
            self.assertIsInstance(image, np.ndarray, f"Image is not in numpy array format.")
            self.assertEqual(image.ndim, 3, "Image does not have 3 dimensions (H, W, C).")

            # 检查标签格式，假设标签是 numpy 数组，并且是一个二维数组
            self.assertIsInstance(label, np.ndarray, f"Label is not in numpy array format.")
            self.assertEqual(label.ndim, 2, "Label does not have 2 dimensions (H, W).")

    def test_empty_data_list(self):
        """
      测试如果数据列表为空时，抛出合适的异常
      """
        self.dataset.data_list = []  # 手动设置 data_list 为空
        with self.assertRaises(ValueError, msg="Data list is empty! Check your dataset paths."):
            self.dataset.full_init()  # 假设这是初始化数据集的函数


if __name__ == '__main__':
    unittest.main()
