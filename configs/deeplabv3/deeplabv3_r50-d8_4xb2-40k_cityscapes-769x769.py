_base_ = [
    '../_base_/models/deeplabv3_r50-d8.py',
    '../_base_/datasets/UAV.py', '../_base_/default_runtime.py',
    '../_base_/schedules/schedule_20k.py'
]
crop_size = (378, 672)
data_preprocessor = dict(size=crop_size)
model = dict(
    data_preprocessor=data_preprocessor,
    decode_head=dict(align_corners=True),
    auxiliary_head=dict(align_corners=True),
    test_cfg=dict(mode='slide', crop_size=(378, 672), stride=(200, 200)))
