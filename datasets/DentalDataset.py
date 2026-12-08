import numpy as np
import os
import torch
import torch.utils.data as data
import trimesh
from datasets.text_variants import ClinicalTextProvider
from utils.builder import DATASETS
from utils.pointcloud import read_pointcloud
from utils.rotation import matrix_to_rotation_6d


GEOMETRY_KEYS = (
    'feats',
    'center',
    'cordinates',
    'faces',
    'Fs',
    'before_points',
    'after_points',
    'centroid',
    'after_centroid',
    'gt_params',
    'masks',
)


def load_mesh_shape(mesh, request=[], seed=None):

    F = mesh.faces
    V = mesh.vertices

    Fs = mesh.faces.shape[0]
    face_coordinate = V[F.flatten()].reshape(-1, 9)

    face_center = V[F.flatten()].reshape(-1, 3, 3).mean(axis=1)
    # 法向量
    vertex_normals = mesh.vertex_normals
    face_normals = mesh.face_normals
    # 曲率信息
    face_curvs = np.vstack([
        (vertex_normals[F[:, 0]] * face_normals).sum(axis=1),
        (vertex_normals[F[:, 1]] * face_normals).sum(axis=1),
        (vertex_normals[F[:, 2]] * face_normals).sum(axis=1),
    ])

    feats = []
    if 'area' in request:
        feats.append(mesh.area_faces)
    if 'normal' in request:
        feats.append(face_normals.T)
    if 'center' in request:
        feats.append(face_center.T)
    if 'face_angles' in request:
        feats.append(np.sort(mesh.face_angles, axis=1).T)
    if 'curvs' in request:
        feats.append(np.sort(face_curvs, axis=0))

    feats = np.vstack(feats).astype(np.float32, copy=False)
    patch_num = Fs // 4 // 4 // 4
    allindex = np.arange(Fs, dtype=np.int32)
    indices = allindex.reshape(-1, patch_num).transpose(1, 0)

    feats_patch = feats[:, indices].astype(np.float32, copy=False)
    center_patch = face_center[indices].astype(np.float32, copy=False)
    cordinates_patch = face_coordinate[indices].astype(np.float32, copy=False)
    faces_patch = mesh.faces[indices].astype(np.int32, copy=False)

    feats_patcha = np.concatenate((feats_patch, np.zeros((10, 256 - patch_num, 64), dtype=np.float32)), 1)
    center_patcha = np.concatenate((center_patch, np.zeros((256 - patch_num, 64, 3), dtype=np.float32)), 0)
    cordinates_patcha = np.concatenate((cordinates_patch, np.zeros((256 - patch_num, 64, 9), dtype=np.float32)), 0)
    faces_patcha = np.concatenate((faces_patch, np.zeros((256 - patch_num, 64, 3), dtype=np.int32)), 0)
    Fs_patcha = np.float32(Fs)

    return feats_patcha, center_patcha, cordinates_patcha, faces_patcha, Fs_patcha


def discover_tooth_paths(index, dataroot, before_path, after_path):
    available_teeth = []
    for tooth_index in range(32):
        obj_path = os.path.join(dataroot, f'{index}_{tooth_index}.obj')
        before_file = os.path.join(before_path, f'{index}_{tooth_index}.ply')
        after_file = os.path.join(after_path, f'{index}_{tooth_index}.ply')
        if (
            os.path.exists(obj_path)
            and os.path.exists(before_file)
            and os.path.exists(after_file)
        ):
            available_teeth.append(
                (tooth_index, obj_path, before_file, after_file)
            )
    return available_teeth


def load_geometry_case(
    index,
    dataroot,
    paramroot,
    before_path,
    after_path,
    npoint,
    tooth_paths=None,
):
    """Load one deterministic geometry target, independent of text variants."""
    feats = np.zeros((32, 10, 256, 64), dtype=np.float32)
    center = np.zeros((32, 256, 64, 3), dtype=np.float32)
    cordinates = np.zeros((32, 256, 64, 9), dtype=np.float32)
    faces = np.zeros((32, 256, 64, 3), dtype=np.int32)
    Fs = np.zeros(32, dtype=np.float32)
    before_points = np.zeros((32, npoint, 3), dtype=np.float32)
    after_points = np.zeros((32, npoint, 3), dtype=np.float32)
    centroid = np.zeros((32, 3), dtype=np.float32)
    after_centroid = np.zeros((32, 3), dtype=np.float32)
    masks = np.zeros((32,), dtype=np.int32)

    matrix_path = os.path.join(paramroot, f'{index}.npy')
    matrix = np.load(matrix_path).astype(np.float32, copy=False)
    if tooth_paths is None:
        tooth_paths = discover_tooth_paths(
            index, dataroot, before_path, after_path
        )
    for tooth_index, obj_path, before_file, after_file in tooth_paths:
        mesh = trimesh.load_mesh(obj_path, process=False)
        masks[tooth_index] = 1
        before = read_pointcloud(before_file)
        before_points[tooth_index] = before[:npoint]
        centroid[tooth_index] = before[npoint]
        after = read_pointcloud(after_file)
        after_points[tooth_index] = after[:npoint]
        after_centroid[tooth_index] = after[npoint]
        (
            feats[tooth_index],
            center[tooth_index],
            cordinates[tooth_index],
            faces[tooth_index],
            Fs[tooth_index],
        ) = load_mesh_shape(mesh, request=['area', 'face_angles', 'curvs', 'normal'])

    rot6d = matrix_to_rotation_6d(torch.from_numpy(matrix))
    gt_params = torch.cat([torch.from_numpy(after_centroid), rot6d], dim=-1)
    return {
        'feats': feats,
        'center': center,
        'cordinates': cordinates,
        'faces': faces,
        'Fs': Fs,
        'before_points': before_points,
        'after_points': after_points,
        'centroid': centroid,
        'after_centroid': after_centroid,
        'gt_params': gt_params,
        'masks': masks,
    }


@DATASETS.register_module()
class DentalDataset(data.Dataset):
    def __init__(self, config):
        super().__init__()
        self.feats = ['area', 'face_angles', 'curvs', 'normal']
        self.dataroot = config.dataroot
        self.paramroot = config.paramroot
        self.before_path = config.before_path
        self.after_path = config.after_path
        self.npoint = config.npoint
        with open(config.file) as f:
            self.indexes = [(i.strip()) for i in f.readlines()]
        self.train = config.train
        self.text_provider = ClinicalTextProvider(self.indexes, config)

        self.sample_tooth_paths = [
            discover_tooth_paths(
                index, self.dataroot, self.before_path, self.after_path
            )
            for index in self.indexes
        ]

    def __getitem__(self, idx):
        index = self.indexes[idx]
        geometry = load_geometry_case(
            index=index,
            dataroot=self.dataroot,
            paramroot=self.paramroot,
            before_path=self.before_path,
            after_path=self.after_path,
            npoint=self.npoint,
            tooth_paths=self.sample_tooth_paths[idx],
        )
        # PubMedBERT returns float [10, 768]; learned attributes return int [10].
        text_feature = self.text_provider.get(index)
        return (
            index,
            *(geometry[key] for key in GEOMETRY_KEYS),
            text_feature,
        )


    def __len__(self):
        return len(self.indexes)

    def get_text_variant_metadata(self):
        return self.text_provider.metadata()
