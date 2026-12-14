from pathlib import Path
ROOT = Path(__file__).resolve().parent
from i2pack_sdf import add_occupancy_sdf, heightmap_occupancy
import numpy as np
import random
import os
import argparse
import pdb
import pybullet as p
import time
import string
from PIL import Image
import PIL
import copy
import multiprocessing

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def fill_template(template, replace, obj_filename=None):
    filepath = os.path.dirname(os.path.abspath(__file__))
    template = os.path.join(filepath, template)
    with open(template, 'r') as file:
        fdata = file.read()
    for field in replace:
        for i in range(len(replace[field])):
            fdata = fdata.replace(f'{field}{i}', str(replace[field][i]))
    if obj_filename is not None:
        fdata = fdata.replace('FILENAME', obj_filename)
    alphabet = string.ascii_lowercase + string.digits
    rname = ''.join(random.choices(alphabet, k=16))
    fname = f'{template}.{rname}'
    with open(fname, 'w') as file:
        file.write(fdata)
    return fname

def add_object(urdf, pose, category='rigid', scale=1):
    fixed_base = 1 if category == 'fixed' else 0
    obj_id = p.loadURDF(urdf, pose[0], pose[1], useFixedBase=fixed_base, globalScaling=scale)
    return obj_id

def initialize_packing(disp=True):
    hz = 240
    p.connect(p.GUI if disp else p.DIRECT)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    p.setPhysicsEngineParameter(enableFileCaching=0)
    assets_path = os.path.dirname(os.path.abspath(__file__))
    p.setAdditionalSearchPath(assets_path)
    p.setTimeStep(1.0 / hz)
    if disp:
        target = p.getDebugVisualizerCamera()[11]
        p.resetDebugVisualizerCamera(cameraDistance=1.1, cameraYaw=90, cameraPitch=-25, cameraTargetPosition=target)
    reset_packing()

def reset_packing():
    p.resetSimulation()
    p.setGravity(0, 0, -9.8)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    p.loadURDF('ravens/plane/plane.urdf', (0, 0, -0.001))
    p.loadURDF('ravens/ur5/workspace.urdf', (0.5, 0, 0))
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    zone_size = tuple([0.4, 0.4, 0.3])
    zone_pose = ([0.5, 0, zone_size[2] / 2], [0, 0, np.pi / 2, 0])
    container_template = 'ravens/container/container-template.urdf'
    half = np.float32(zone_size) / 2
    replace = {'DIM': zone_size, 'HALF': half}
    container_urdf = fill_template(container_template, replace)
    add_object(container_urdf, zone_pose, 'fixed')
    os.remove(container_urdf)

def get_current_scene_state(args):
    voxel_resolution = 0.2
    viewMatrix = p.computeViewMatrix(cameraEyePosition=[0.5, 0, 2.9], cameraTargetPosition=[0.5, 0, 0], cameraUpVector=[1, 0, 0])
    projectionMatrix = p.computeProjectionMatrixFOV(fov=10.0, aspect=1.0, nearVal=0.1, farVal=2.9)
    width, height, rgbImg, depthImg, segImg = p.getCameraImage(width=250, height=250, viewMatrix=viewMatrix, projectionMatrix=projectionMatrix)
    depthImg2 = depthImg[25:225, 26:226]
    proj_matrix = np.asarray(projectionMatrix).reshape([4, 4], order='F')
    view_matrix = np.asarray(viewMatrix).reshape([4, 4], order='F')
    tran_pix_world = np.linalg.inv(np.matmul(proj_matrix, view_matrix))
    y, x = np.mgrid[-1:1:2 / depthImg2.shape[0], -1:1:2 / depthImg2.shape[1]]
    y *= -1.0
    x, y, z = (x.reshape(-1), y.reshape(-1), depthImg2.reshape(-1))
    h = np.ones_like(z)
    pixels = np.stack([x, y, z, h], axis=1)
    pixels[:, 2] = 2 * pixels[:, 2] - 1
    points = np.matmul(tran_pix_world, pixels.T).T
    points /= points[:, 3:4]
    points = points[:, :3]
    scene_top_down = np.zeros(depthImg2.shape)
    for i in range(depthImg2.shape[0]):
        for j in range(depthImg2.shape[1]):
            scene_top_down[i, j] = np.round(points[depthImg2.shape[0] * i + j, 2] / voxel_resolution * 100.0)
    scene_top_down = np.asarray(Image.fromarray(scene_top_down).transpose(PIL.Image.FLIP_LEFT_RIGHT).transpose(PIL.Image.FLIP_TOP_BOTTOM))
    scene_top_down = scene_top_down.astype('int')
    if args.down_sample:
        import skimage
        import skimage.measure
        scene_top_down = skimage.measure.block_reduce(scene_top_down, (4, 4), np.max)
    return scene_top_down

def get_object_heightmaps(obj_occ):
    obj_size = obj_occ.shape
    obj_top_down = obj_size[2] - np.argmax(np.flip(obj_occ, 2), 2) - np.logical_not(np.any(obj_occ, 2)) * obj_size[2]
    obj_bottom_up = np.argmax(obj_occ, 2) + np.logical_not(np.any(obj_occ, 2)) * 1000
    return (obj_top_down, obj_bottom_up)

def insert_an_object(dataset_tag, obj_name, obj_pose, obj_scale, obj_volume, obj_color):
    if os.path.isfile(os.path.join('./oop_objects/' + obj_name + '/adjusted_textured_mesh_icp/textured.obj')):
        obj_template = 'ravens/packOBJ/oop2_obj_template.urdf'
        urdf = fill_template(obj_template, [], obj_filename=obj_name)
    else:
        obj_template = 'ravens/packOBJ/oop3_obj_template.urdf'
        urdf = fill_template(obj_template, [], obj_filename=obj_name)
    scene_obj_id = add_object(urdf, obj_pose, scale=obj_scale)
    print('obj vol', obj_volume)
    p.changeDynamics(scene_obj_id, -1, mass=obj_volume * 10, lateralFriction=1.0, spinningFriction=1.0)
    p.changeVisualShape(scene_obj_id, -1, rgbaColor=obj_color)
    os.remove(urdf)
    return scene_obj_id

def get_sdf_objective(scene_sdf, obj_occ, obj_volume, obj_top_down, i, j, z):
    obj_size = obj_occ.shape
    z = max(min(int(np.floor(z)), scene_sdf.shape[2] - obj_size[2]), 0)
    objectives = (z, 5.0 / 2 * (scene_sdf[i:i + obj_size[0], j:j + obj_size[1], z:z + obj_size[2]] * obj_occ).sum() / obj_occ.sum(), 20.0 / 2 * (1.0 - obj_volume ** (1 / 3) / (obj_size[0] * obj_size[1] * obj_size[2]) ** (1 / 3)), 0.0)
    objective_ = objectives[0] + objectives[1] + objectives[2] + objectives[3]
    return (objective_, objectives[0], objectives[1], objectives[2], objectives[3])

def get_size_balance_term(scene_occ, obj_occ, obj_volume):
    scene_size = scene_occ.shape
    obj_size = obj_occ.shape
    objective_ = 200 * (1.0 - (obj_size[0] * 4 * obj_size[1] * 4 * obj_size[2]) ** (1 / 3) / (scene_size[0] * 4 * scene_size[1] * 4 * scene_size[2]) ** (1 / 3))
    return objective_

def interpolate_bilinear(array_in, out_shape):
    height_in, width_in = array_in.shape
    height_out, width_out = out_shape
    array_out = np.zeros(out_shape)
    for i in range(height_out):
        for j in range(width_out):
            x_out = j / width_out
            y_out = i / height_out
            x_in = x_out * width_in
            y_in = y_out * height_in
            x_prev = int(np.floor(x_in))
            x_next = x_prev + 1
            y_prev = int(np.floor(y_in))
            y_next = y_prev + 1
            x_prev = min(x_prev, width_in - 1)
            x_next = min(x_next, width_in - 1)
            y_prev = min(y_prev, height_in - 1)
            y_next = min(y_next, height_in - 1)
            Dy_next = y_next - y_in
            Dy_prev = 1.0 - Dy_next
            Dx_next = x_next - x_in
            Dx_prev = 1.0 - Dx_next
            array_out[i][j] = Dy_prev * (array_in[y_next][x_prev] * Dx_next + array_in[y_next][x_next] * Dx_prev) + Dy_next * (array_in[y_prev][x_prev] * Dx_next + array_in[y_prev][x_next] * Dx_prev)
    return array_out

def recover_voxel(in_six_views):
    obj_top, obj_bottom, obj_left, obj_right, obj_front, obj_back = in_six_views
    recover_occ = np.ones((obj_top.shape[0], obj_top.shape[1], obj_left.shape[1]))
    for i in range(recover_occ.shape[0]):
        for j in range(recover_occ.shape[1]):
            recover_occ[i, j, 0:obj_bottom[i, j]] = 0
            recover_occ[i, j, recover_occ.shape[2] - obj_top[i, j]:recover_occ.shape[2]] = 0
    for i in range(recover_occ.shape[0]):
        for j in range(recover_occ.shape[2]):
            recover_occ[i, 0:obj_left[i, j], j] = 0
            recover_occ[i, recover_occ.shape[1] - obj_right[i, j]:recover_occ.shape[1], j] = 0
    for i in range(recover_occ.shape[1]):
        for j in range(recover_occ.shape[2]):
            recover_occ[0:obj_back[i, j], i, j] = 0
            recover_occ[recover_occ.shape[0] - obj_front[i, j]:recover_occ.shape[0], i, j] = 0
    return recover_occ

def down_sample_occ(dense_voxel):
    out_voxel = np.zeros((int(np.ceil(dense_voxel.shape[0] / 4)), int(np.ceil(dense_voxel.shape[1] / 4)), dense_voxel.shape[2]))
    for ii in range(out_voxel.shape[0]):
        for jj in range(out_voxel.shape[1]):
            for kk in range(out_voxel.shape[2]):
                if dense_voxel[ii * 4:(ii + 1) * 4, jj * 4:(jj + 1) * 4, kk].any():
                    out_voxel[ii, jj, kk] = 1
    return out_voxel.astype(bool)

def down_sample_vol(dense_voxel):
    occupied_cnt = 0
    for ii in range(int(np.ceil(dense_voxel.shape[0] / 5))):
        for jj in range(int(np.ceil(dense_voxel.shape[1] / 5))):
            for kk in range(int(np.ceil(dense_voxel.shape[2] / 5))):
                if dense_voxel[ii * 5:(ii + 1) * 5, jj * 5:(jj + 1) * 5, kk * 5:(kk + 1) * 5].any():
                    occupied_cnt += 1
    return occupied_cnt * 0.01 ** 3
import torch
from i2pack_model import *
network1 = None
global edge_d
edge_d = 3
alpha = 1.4

class PackingTree:

    def __init__(self, scene_top_down, start_obj_volume, candidate_objects, his_constraints, max_depth, topk, network_candidates=400):
        self.scene_top_down = scene_top_down
        self.start_obj_volume = start_obj_volume
        self.candidate_objects = candidate_objects
        self.partial_order, self.spatial_relation, self.list_history = his_constraints
        self.root = PackingTreeNode([], [], self.scene_top_down, self.start_obj_volume, 0, None)
        self.root.cached_occupancy = scene_occ.astype(bool).copy()
        self.root.cached_sdf = scene_sdf.copy()
        self.total_tree_nodes = 0
        list_obj_ids, list_obj_occs, list_obj_six_views = self.candidate_objects
        self.current_depth = 0
        self.max_depth = max_depth
        self.topk = topk
        self.network_candidates = network_candidates
        self.alpha = alpha
        self.extend_tree(self.root)
        print('total tree nodes', self.total_tree_nodes)
        best_compactness = 0
        best_node = None
        best_compactness, best_node = self.get_best_packing_plan(self.root, best_compactness, best_node)
        self.best_node = best_node
        self.best_compactness = best_compactness

    def extend_tree(self, current_node):
        if current_node.current_cnt > self.max_depth:
            return
        recorded_memories = []
        if len(current_node.children) != 0:
            for child_node in current_node.children:
                for p_id in range(len(child_node.list_of_object_info)):
                    i_object = child_node.list_of_object_info[p_id]['i_object']
                    obj_top_down = child_node.list_of_object_info[p_id]['top_down']
                    rx, ry, rz, tmp_i, tmp_j, int_z = child_node.list_of_placements[p_id]
                    obj_occs = list_obj_occs[i_object]
                    memory = (None, i_object, rx, ry, rz, tmp_i, tmp_j, int_z, [obj_top_down.shape[0], obj_top_down.shape[1], obj_top_down.max()], obj_occs['mesh_volume'])
                    if memory not in recorded_memories:
                        recorded_memories.append(memory)
        sorted_memories = self.get_best_placements(current_node, recorded_memories)
        if sorted_memories is None:
            return
        sorted_memories = sorted_memories + recorded_memories
        list_obj_ids, list_obj_occs, list_obj_six_views = self.candidate_objects
        for idx, (_, i_object, rx, ry, rz, tmp_i, tmp_j, int_z, _, _) in enumerate(sorted_memories):
            current_step_packed_list = [info['i_object'] for info in current_node.list_of_object_info]
            his_packed_list = [his[0] for his in self.list_history]
            if i_object in current_step_packed_list:
                continue
            skip_flag = 0
            for current_step_packed in current_step_packed_list:
                if [list_obj_ids[current_step_packed], list_obj_ids[i_object]] in self.partial_order:
                    skip_flag = 1
                    break
            for his_packed in his_packed_list:
                if [his_packed, list_obj_ids[i_object]] in self.partial_order:
                    skip_flag = 1
                    break
            if skip_flag == 1:
                continue
            obj_occs = list_obj_occs[i_object]
            obj_top_down = obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_low_res_top_down']
            obj_bottom_up = obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_low_res_bottom_up']
            updated_list_of_object_info = current_node.list_of_object_info + [{'i_object': i_object, 'top_down': obj_top_down, 'bottom_up': obj_bottom_up, 'volume': obj_occs['mesh_volume']}]
            updated_list_of_placements = current_node.list_of_placements + [{'placement': (rx, ry, rz, tmp_i, tmp_j, int_z)}]
            updated_conflict_area = np.zeros(self.scene_top_down.shape)
            updated_conflict_area[tmp_i:tmp_i + obj_top_down.shape[0], tmp_j:tmp_j + obj_top_down.shape[1]] = 1
            cnt_new_placements = 1
            for jdx, (_, j_object, rx2, ry2, rz2, tmp_i2, tmp_j2, int_z2, _, _) in enumerate(sorted_memories):
                if jdx == idx or i_object == j_object:
                    continue
                current_step_packed_list = [info['i_object'] for info in updated_list_of_object_info]
                his_packed_list = [his[0] for his in self.list_history]
                if j_object in current_step_packed_list:
                    continue
                skip_flag = 0
                for current_step_packed in current_step_packed_list:
                    if [list_obj_ids[current_step_packed], list_obj_ids[j_object]] in self.partial_order:
                        skip_flag = 1
                        break
                for his_packed in his_packed_list:
                    if [his_packed, list_obj_ids[j_object]] in self.partial_order:
                        skip_flag = 1
                        break
                if skip_flag == 1:
                    continue
                obj_occs2 = list_obj_occs[j_object]
                obj_top_down2 = obj_occs2['rx_' + str(rx2) + '_ry_' + str(ry2) + '_rz_' + str(rz2) + '_low_res_top_down']
                obj_bottom_up2 = obj_occs2['rx_' + str(rx2) + '_ry_' + str(ry2) + '_rz_' + str(rz2) + '_low_res_bottom_up']
                if (updated_conflict_area[tmp_i2:tmp_i2 + obj_top_down2.shape[0], tmp_j2:tmp_j2 + obj_top_down2.shape[1]] == 1).any():
                    continue
                updated_list_of_object_info.append({'i_object': j_object, 'top_down': obj_top_down2, 'bottom_up': obj_bottom_up2, 'volume': obj_occs2['mesh_volume']})
                updated_list_of_placements.append({'placement': (rx2, ry2, rz2, tmp_i2, tmp_j2, int_z2)})
                updated_conflict_area[tmp_i2:tmp_i2 + obj_top_down2.shape[0], tmp_j2:tmp_j2 + obj_top_down2.shape[1]] = 1
                cnt_new_placements += 1
            new_node = PackingTreeNode(updated_list_of_object_info, updated_list_of_placements, self.scene_top_down, self.start_obj_volume, current_node.current_cnt + cnt_new_placements, current_node)
            current_node.children.append(new_node)
            self.total_tree_nodes += 1
        for child_node in current_node.children:
            self.extend_tree(child_node)

    def emphasize_area(self, outmaps1, current_node):
        global edge_d
        d = edge_d
        outmaps1 = torch.nn.functional.interpolate(outmaps1.reshape(1, -1, 32, 32), size=(50, 50), mode='bilinear', align_corners=True)[0].reshape(-1, 64, 50, 50)
        outmaps1 = outmaps1 - outmaps1.min()
        list_obj_ids, list_obj_occs, list_obj_six_views = self.candidate_objects
        for i_object in range(len(list_obj_ids)):
            current_step_packed_list = [info['i_object'] for info in current_node.list_of_object_info]
            his_packed_list = [his[0] for his in self.list_history]
            if i_object in current_step_packed_list:
                continue
            skip_flag = 0
            for current_step_packed in current_step_packed_list:
                if [list_obj_ids[current_step_packed], list_obj_ids[i_object]] in self.partial_order:
                    skip_flag = 1
                    break
            for his_packed in his_packed_list:
                if [his_packed, list_obj_ids[i_object]] in self.partial_order:
                    skip_flag = 1
                    break
            if skip_flag == 1:
                continue
            obj_id = list_obj_ids[i_object]
            obj_occs = list_obj_occs[i_object]
            score_range_i = outmaps1[i_object].reshape(-1, 50 * 50).max(dim=1)[0] - outmaps1[i_object].reshape(-1, 50 * 50).min(dim=1)[0]
            for relation in self.spatial_relation:
                [obj_a, rela, obj_b] = relation
                if obj_a == obj_id and obj_b == 'boundary':
                    for rx in range(4):
                        for ry in range(4):
                            for rz in [0, 2, 4, 6]:
                                obj_top_down = obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_low_res_top_down']
                                left_bound = obj_top_down.shape[0] // 2
                                right_bound = outmaps1.shape[2] - obj_top_down.shape[0] // 2
                                top_bound = obj_top_down.shape[1] // 2
                                bottom_bound = outmaps1.shape[3] - obj_top_down.shape[1] // 2
                                outmaps1[i_object, rx * 16 + ry * 4 + rz // 2, max(0, left_bound - d):min(50, left_bound + d), max(0, top_bound - d):min(50, bottom_bound + d)] -= score_range_i[rx * 16 + ry * 4 + rz // 2] * self.alpha
                                outmaps1[i_object, rx * 16 + ry * 4 + rz // 2, max(0, right_bound - d):min(50, right_bound + d), max(0, top_bound - d):min(50, bottom_bound + d)] -= score_range_i[rx * 16 + ry * 4 + rz // 2] * self.alpha
                                outmaps1[i_object, rx * 16 + ry * 4 + rz // 2, max(0, left_bound - d):min(50, right_bound + d), max(0, top_bound - d):min(50, top_bound + d)] -= score_range_i[rx * 16 + ry * 4 + rz // 2] * self.alpha
                                outmaps1[i_object, rx * 16 + ry * 4 + rz // 2, max(0, left_bound - d):min(50, right_bound + d), max(0, bottom_bound - d):min(50, bottom_bound + d)] -= score_range_i[rx * 16 + ry * 4 + rz // 2] * self.alpha
                if obj_a == obj_id and rela in ['on', 'inside', 'in']:
                    for idx in range(len(current_node.list_of_object_info)):
                        info = current_node.list_of_object_info[idx]
                        placement = current_node.list_of_placements[idx]
                        if list_obj_ids[info['i_object']] == obj_b:
                            obj_b_top_down = info['top_down']
                            obj_b_pose = placement['placement']
                            tmp_i_b = obj_b_pose[3] + obj_b_top_down.shape[0] // 2
                            tmp_j_b = obj_b_pose[4] + obj_b_top_down.shape[1] // 2
                            outmaps1[i_object, :, max(0, tmp_i_b - d):min(50, tmp_i_b + d), max(0, tmp_j_b - d):min(50, tmp_j_b + d)] -= score_range_i.unsqueeze(1).unsqueeze(2) * self.alpha
                    for history in self.list_history:
                        if history[0] == obj_b:
                            tmp_i_b = int((history[2][0] + history[2][1]) / 2)
                            tmp_j_b = int((history[2][2] + history[2][3]) / 2)
                            outmaps1[i_object, :, max(0, tmp_i_b - d):min(50, tmp_i_b + d), max(0, tmp_j_b - d):min(50, tmp_j_b + d)] -= score_range_i.unsqueeze(1).unsqueeze(2) * self.alpha
                if obj_a == obj_id and rela in ['near'] and (obj_b != 'boundary'):
                    for idx in range(len(current_node.list_of_object_info)):
                        info = current_node.list_of_object_info[idx]
                        placement = current_node.list_of_placements[idx]
                        if list_obj_ids[info['i_object']] == obj_b:
                            obj_b_top_down = info['top_down']
                            obj_b_pose = placement['placement']
                            tmp_i_b = obj_b_pose[3]
                            tmp_j_b = obj_b_pose[4]
                            for rx in range(4):
                                for ry in range(4):
                                    for rz in [0, 2, 4, 6]:
                                        obj_top_down = obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_low_res_top_down']
                                        left_bound = max(obj_top_down.shape[0] // 2, tmp_i_b - obj_top_down.shape[0] // 2 - d)
                                        right_bound = min(outmaps1.shape[2] - obj_top_down.shape[0] // 2, tmp_i_b + obj_b_top_down.shape[0] + obj_top_down.shape[0] // 2 + d)
                                        top_bound = max(obj_top_down.shape[1] // 2, tmp_j_b - obj_top_down.shape[1] // 2 - d)
                                        bottom_bound = min(outmaps1.shape[3] - obj_top_down.shape[1] // 2, tmp_j_b + obj_b_top_down.shape[1] + obj_top_down.shape[1] // 2 + d)
                                        outmaps1[i_object, rx * 16 + ry * 4 + rz // 2, max(0, left_bound):min(50, left_bound + d), max(0, top_bound - d):min(50, bottom_bound + d)] -= score_range_i[rx * 16 + ry * 4 + rz // 2] * self.alpha
                                        outmaps1[i_object, rx * 16 + ry * 4 + rz // 2, max(0, right_bound - d):min(50, right_bound), max(0, top_bound - d):min(50, bottom_bound + d)] -= score_range_i[rx * 16 + ry * 4 + rz // 2] * self.alpha
                                        outmaps1[i_object, rx * 16 + ry * 4 + rz // 2, max(0, left_bound - d):min(50, right_bound + d), max(0, top_bound):min(50, top_bound + d)] -= score_range_i[rx * 16 + ry * 4 + rz // 2] * self.alpha
                                        outmaps1[i_object, rx * 16 + ry * 4 + rz // 2, max(0, left_bound - d):min(50, right_bound + d), max(0, bottom_bound - d):min(50, bottom_bound)] -= score_range_i[rx * 16 + ry * 4 + rz // 2] * self.alpha
                    for history in self.list_history:
                        if history[0] == obj_b:
                            for rx in range(4):
                                for ry in range(4):
                                    for rz in [0, 2, 4, 6]:
                                        obj_top_down = obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_low_res_top_down']
                                        left_bound = max(obj_top_down.shape[0] // 2, history[2][0] - obj_top_down.shape[0] // 2 - d)
                                        right_bound = min(outmaps1.shape[2] - obj_top_down.shape[0] // 2, history[2][1] + obj_top_down.shape[0] // 2 + d)
                                        top_bound = max(obj_top_down.shape[1] // 2, history[2][2] - obj_top_down.shape[1] // 2 - d)
                                        bottom_bound = min(outmaps1.shape[3] - obj_top_down.shape[1] // 2, history[2][3] + obj_top_down.shape[1] // 2 + d)
                                        outmaps1[i_object, rx * 16 + ry * 4 + rz // 2, max(0, left_bound):min(50, left_bound + d), max(0, top_bound - d):min(50, bottom_bound + d)] -= score_range_i[rx * 16 + ry * 4 + rz // 2] * self.alpha
                                        outmaps1[i_object, rx * 16 + ry * 4 + rz // 2, max(0, right_bound - d):min(50, right_bound), max(0, top_bound - d):min(50, bottom_bound + d)] -= score_range_i[rx * 16 + ry * 4 + rz // 2] * self.alpha
                                        outmaps1[i_object, rx * 16 + ry * 4 + rz // 2, max(0, left_bound - d):min(50, right_bound + d), max(0, top_bound):min(50, top_bound + d)] -= score_range_i[rx * 16 + ry * 4 + rz // 2] * self.alpha
                                        outmaps1[i_object, rx * 16 + ry * 4 + rz // 2, max(0, left_bound - d):min(50, right_bound + d), max(0, bottom_bound - d):min(50, bottom_bound)] -= score_range_i[rx * 16 + ry * 4 + rz // 2] * self.alpha
        outmaps1 = torch.nn.functional.interpolate(outmaps1.reshape(1, -1, 50, 50), size=(32, 32), mode='bilinear', align_corners=True)[0].reshape(-1, 64, 32, 32)
        return outmaps1

    def get_best_placements(self, current_node, recorded_memories):
        list_obj_ids, list_obj_occs, list_obj_six_views = self.candidate_objects
        node_scene_top_down = current_node.get_final_scene_top_down()
        node_sdf = current_node.get_scene_sdf()
        inputs = torch.cat((torch.tensor(node_scene_top_down).cuda().unsqueeze(0).unsqueeze(0).repeat(len(list_obj_ids), 1, 1, 1), torch.tensor(list_obj_six_views).cuda()), axis=1).float()
        import torch.nn.functional as F
        inputs = F.interpolate(inputs, (32, 32), mode='bilinear')
        outmaps1 = network1(inputs)[0].detach()
        outmaps1 = self.emphasize_area(outmaps1, current_node)
        outmaps1 = outmaps1[:, 0:4, :, :].reshape(len(list_obj_ids), -1)
        argmins1 = torch.topk(outmaps1, self.network_candidates, largest=False, dim=-1)[1].cpu().numpy().reshape(len(list_obj_ids), -1)
        minvals1 = torch.topk(outmaps1, self.network_candidates, largest=False, dim=-1)[0].cpu().numpy().reshape(len(list_obj_ids), -1)
        sorted_argmins = argmins1
        minvals = minvals1
        list_memories = []
        for i_object in range(len(list_obj_ids)):
            current_step_packed_list = [info['i_object'] for info in current_node.list_of_object_info]
            his_packed_list = [his[0] for his in self.list_history]
            recorded_packed_list = [memory[0] for memory in recorded_memories]
            if i_object in current_step_packed_list:
                continue
            skip_flag = 0
            for current_step_packed in current_step_packed_list:
                if [list_obj_ids[current_step_packed], list_obj_ids[i_object]] in self.partial_order:
                    skip_flag = 1
                    break
            for his_packed in his_packed_list:
                if [his_packed, list_obj_ids[i_object]] in self.partial_order:
                    skip_flag = 1
                    break
            if skip_flag == 1:
                continue
            if i_object in recorded_packed_list:
                continue
            obj_occs = list_obj_occs[i_object]
            tmp_memory = []
            tmp_best_objective = []
            last_r = -1
            for tk in range(len(minvals[i_object])):
                if minvals[i_object][tk] == outmaps1[i_object].max():
                    continue
                tmp_r = int(np.floor(sorted_argmins[i_object][tk] / (32 * 32)))
                tmp_i = int(np.round(int(np.floor(sorted_argmins[i_object][tk] / 32)) % 32 / 32.0 * 50.0))
                tmp_j = int(np.round(sorted_argmins[i_object][tk] % 32 / 32.0 * 50.0))
                rx = int(np.floor(tmp_r / (4 * 4)))
                ry = int(np.floor(tmp_r / 4)) % 4
                rz = tmp_r % 4 * 2
                if not (rx == 0 and ry == 0):
                    continue
                if last_r != tmp_r:
                    obj_top_down = obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_low_res_top_down']
                    obj_bottom_up = obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_low_res_bottom_up']
                    obj_occ = obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_obj_occ']
                last_r = tmp_r
                tmp_i -= int(np.floor((obj_top_down.shape[0] + 1) / 2))
                tmp_j -= int(np.floor((obj_top_down.shape[1] + 1) / 2))
                if tmp_i > node_scene_top_down.shape[0] - obj_top_down.shape[0] or tmp_j > node_scene_top_down.shape[1] - obj_top_down.shape[1] or tmp_i < 0 or (tmp_j < 0):
                    continue
                slice_depths = node_scene_top_down[tmp_i:tmp_i + obj_top_down.shape[0], tmp_j:tmp_j + obj_top_down.shape[1]]
                z = max((slice_depths - obj_bottom_up).max(), 0)
                if z + obj_top_down.max() >= 150:
                    continue
                objective_, _, _, _, _ = get_sdf_objective(node_sdf, obj_occ, obj_occs['mesh_volume'], obj_top_down, tmp_i, tmp_j, z)
                objective_ += get_size_balance_term(scene_occ, obj_occ, obj_occs['mesh_volume'])
                is_optimal = len(tmp_best_objective) < self.topk or objective_ < tmp_best_objective[-1]
                if is_optimal:
                    tmp_best_objective.append(objective_)
                    memory = (objective_, i_object, rx, ry, rz, tmp_i, tmp_j, int(z), [obj_top_down.shape[0], obj_top_down.shape[1], obj_top_down.max()], obj_occs['mesh_volume'])
                    tmp_memory.append(memory)
                    tmp_memory = sorted(tmp_memory, key=lambda x: x[0], reverse=False)
                    tmp_memory = tmp_memory[0:self.topk]
                    tmp_best_objective = sorted(tmp_best_objective, reverse=False)
                    tmp_best_objective = tmp_best_objective[0:self.topk]
            if len(tmp_memory) != 0:
                list_memories += tmp_memory
        if len(list_memories) == 0:
            return None
        else:
            sorted_memories = sorted(list_memories, key=lambda x: x[0], reverse=False)
            return sorted_memories

    def get_best_packing_plan(self, current_node, best_compactness, best_node):
        if len(current_node.children) == 0:
            compactness = current_node.get_compactness()
            if compactness > best_compactness:
                best_compactness = compactness
                best_node = current_node
        else:
            compactness = current_node.get_compactness()
            if compactness > best_compactness:
                best_compactness = compactness
                best_node = current_node
            for child_node in current_node.children:
                compactness, current_node = self.get_best_packing_plan(child_node, best_compactness, best_node)
                if compactness > best_compactness:
                    best_compactness = compactness
                    best_node = current_node
        return (best_compactness, best_node)

    def delete_tree_except(self, current_node, keep_subroot):
        if len(current_node.children) == 0:
            if current_node != keep_subroot:
                del current_node
        else:
            for child_node in current_node.children:
                if child_node != keep_subroot:
                    self.delete_tree_except(child_node, keep_subroot)
            if current_node != keep_subroot:
                del current_node

class PackingTreeNode:

    def __init__(self, list_of_object_info, list_of_placements, start_scene_top_down, start_obj_volume, current_cnt, father):
        self.list_of_object_info = list_of_object_info
        self.list_of_placements = list_of_placements
        self.start_scene_top_down = start_scene_top_down
        self.start_obj_volume = start_obj_volume
        self.current_cnt = current_cnt
        self.father = father
        self.children = []

    def get_scene_sdf(self):
        if not hasattr(self, 'cached_sdf'):
            parent_sdf = self.father.get_scene_sdf()
            self.cached_occupancy = heightmap_occupancy(self.get_final_scene_top_down())
            added = self.cached_occupancy & ~self.father.cached_occupancy
            self.cached_sdf = add_occupancy_sdf(parent_sdf, added)
        return self.cached_sdf

    def get_final_scene_top_down(self):
        import copy
        final_scene_top_down = copy.deepcopy(self.start_scene_top_down)
        for idx in range(len(self.list_of_object_info)):
            obj_info = self.list_of_object_info[idx]
            obj_top_down = obj_info['top_down']
            placement = self.list_of_placements[idx]
            rx, ry, rz, ii, jj, zz = placement['placement']
            patch = final_scene_top_down[ii:ii + obj_top_down.shape[0], jj:jj + obj_top_down.shape[1]]
            occupied_xy = obj_top_down > 0
            patch[occupied_xy] = np.maximum(patch[occupied_xy], zz + obj_top_down[occupied_xy])
        return final_scene_top_down

    def get_compactness(self):
        if not self.list_of_object_info:
            return 0.0
        obj_vol = self.start_obj_volume + sum((info['volume'] for info in self.list_of_object_info))
        height = (self.get_final_scene_top_down() - init_scene_top_down).max() * 0.002
        return obj_vol / (0.4 * 0.4 * height) if height > 0 else 0.0

def ppn_tree_packing(args, scene_top_down, scene_occ, scene_sdf, total_obj_vol, list_obj_occs, list_obj_ids, partial_order, spatial_relation, list_history):
    start_ = time.time()
    time_used = 0.0
    list_six_views = []
    for i_object in range(len(list_obj_ids)):
        obj_occs = list_obj_occs[i_object]
        six_views = []
        for i in range(6):
            tmp_view = obj_occs['obj_six_views'][i]
            tmp_view = interpolate_bilinear(tmp_view, (int(tmp_view.shape[0] / 4), int(tmp_view.shape[1] / 4)))
            if tmp_view.shape[0] > 50:
                tmp_view = tmp_view[int(np.floor((tmp_view.shape[0] - 50) / 2)):tmp_view.shape[0] - int(np.ceil((tmp_view.shape[0] - 50) / 2)), :]
            if tmp_view.shape[1] > 50:
                tmp_view = tmp_view[:, int(np.floor((tmp_view.shape[1] - 50) / 2)):tmp_view.shape[1] - int(np.ceil((tmp_view.shape[1] - 50) / 2))]
            tmp_view = np.pad(tmp_view, ((int(np.floor((scene_top_down.shape[0] - tmp_view.shape[0]) / 2)), int(np.ceil((scene_top_down.shape[0] - tmp_view.shape[0]) / 2))), (int(np.floor((scene_top_down.shape[1] - tmp_view.shape[1]) / 2)), int(np.ceil((scene_top_down.shape[1] - tmp_view.shape[1]) / 2)))), 'constant', constant_values=(-1, -1))
            tmp_view[tmp_view > obj_occs['scaled_recover_voxel'].shape[2 - i // 2] - 1] = -1
            six_views.append(tmp_view)
        list_six_views.append(six_views)
    packing_tree = PackingTree(scene_top_down, total_obj_vol, (list_obj_ids, list_obj_occs, list_six_views), (partial_order, spatial_relation, list_history), max_depth=3, topk=args.tree_topk, network_candidates=args.network_candidates)
    import copy
    best_node = copy.deepcopy(packing_tree.best_node)
    packing_tree.delete_tree_except(packing_tree.root, packing_tree.best_node)
    del packing_tree
    time_used = time.time() - start_
    if best_node is None or len(best_node.list_of_object_info) == 0:
        return (None, time_used)
    else:
        return (best_node, time_used)

def scale_the_object(args, obj_occs, obj_scale):
    new_imgs = []
    for ii in range(6):
        tmp_img = obj_occs['obj_six_views'][ii]
        tmp_img = tmp_img * obj_scale
        scaled_map_size = (int(np.ceil(tmp_img.shape[0] * obj_scale * 1.01)), int(np.ceil(tmp_img.shape[1] * obj_scale * 1.01)))
        new_img = (interpolate_bilinear(tmp_img, scaled_map_size) * obj_scale).astype('int32')
        new_imgs.append(np.floor(new_img).astype(int))
    obj_occs['obj_six_views'] = (new_imgs[0], new_imgs[1], new_imgs[2], new_imgs[3], new_imgs[4], new_imgs[5])
    obj_occs['scaled_recover_voxel'] = recover_voxel(obj_occs['obj_six_views'])
    for rx in range(4):
        for ry in range(4):
            for rz in [0, 2, 4, 6]:
                if args.down_sample:
                    obj_occ = obj_occs['scaled_recover_voxel']
                    obj_occ = np.rot90(obj_occ, rx, (1, 2))
                    obj_occ = np.rot90(obj_occ, 4 - ry, (0, 2))
                    obj_occ = np.rot90(obj_occ, rz // 2, (0, 1))
                    obj_occ = down_sample_occ(obj_occ)
                    obj_top_down, obj_bottom_up = get_object_heightmaps(obj_occ)
                    obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_low_res_top_down'] = obj_top_down
                    obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_low_res_bottom_up'] = obj_bottom_up
                    obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_obj_occ'] = obj_occ
                    obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_bounds'] *= obj_scale
                else:
                    obj_occ = obj_occs['scaled_recover_voxel']
                    obj_occ = np.rot90(obj_occ, rx, (1, 2))
                    obj_occ = np.rot90(obj_occ, 4 - ry, (0, 2))
                    obj_occ = np.rot90(obj_occ, rz // 2, (0, 1))
                    obj_top_down, obj_bottom_up = get_object_heightmaps(obj_occ)
                    obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_low_res_top_down'] = obj_top_down
                    obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_low_res_bottom_up'] = obj_bottom_up
                    obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_obj_occ'] = obj_occ
                    obj_occs['rx_' + str(rx) + '_ry_' + str(ry) + '_rz_' + str(rz) + '_bounds'] *= obj_scale
    obj_occs['mesh_volume'] = down_sample_vol(obj_occs['scaled_recover_voxel'])
    return obj_occs

def update_scene_occ(last_scene_top_down, scene_top_down, scene_occ):
    scene_occ[...] = np.arange(scene_occ.shape[2])[None, None, :] < scene_top_down[:, :, None]
    return (scene_top_down, scene_occ)

def construct_sdf(scene_occ, kernal, use_cuda=False):
    import torch
    import torch.nn.functional as F
    conv_scene_occ = np.pad(scene_occ, ((5, 5), (5, 5), (25, 25)), 'constant', constant_values=((1, 1), (1, 1), (1, 0)))
    k_i = k_j = kernal.shape[0]
    k_k = kernal.shape[2]
    if use_cuda:
        input_ = torch.tensor(conv_scene_occ).float().cuda()
        slices = F.unfold(input_.permute(2, 0, 1).unsqueeze(0), kernel_size=k_i, dilation=1, stride=1).permute(0, 2, 1).view(1, input_.shape[0] - k_i + 1, input_.shape[1] - k_i + 1, input_.shape[2], k_i, k_i)
        slices = slices.reshape((input_.shape[0] - k_i + 1) * (input_.shape[1] - k_i + 1), input_.shape[2], k_i * k_i).unfold(dimension=1, size=k_k, step=1).reshape(input_.shape[0] - k_i + 1, input_.shape[1] - k_i + 1, input_.shape[2] - k_k + 1, k_i, k_i, k_k)
        scene_sdf = torch.zeros(scene_occ.shape).cuda()
        for si in range(4):
            start = si * scene_occ.shape[0] // 4
            end = (si + 1) * scene_occ.shape[0] // 4
            x_part_size = end - start
            if x_part_size == 0:
                continue
            values = (slices[start:end].reshape(x_part_size * scene_occ.shape[1] * scene_occ.shape[2], k_i, k_j, k_k) * kernal).reshape(x_part_size, scene_occ.shape[1] * scene_occ.shape[2], k_i * k_j * k_k)
            values = (values == 0) * 5.0 + values
            scene_sdf[start:end] = torch.min(values, dim=-1)[0].reshape(x_part_size, scene_occ.shape[1], scene_occ.shape[2])
        scene_sdf = scene_sdf.cpu().numpy()
    else:
        input_ = torch.tensor(conv_scene_occ).float()
        slices = F.unfold(input_.permute(2, 0, 1).unsqueeze(0), kernel_size=k_i, dilation=1, stride=1).permute(0, 2, 1).view(1, input_.shape[0] - k_i + 1, input_.shape[1] - k_i + 1, input_.shape[2], k_i, k_i)
        slices = slices.reshape((input_.shape[0] - k_i + 1) * (input_.shape[1] - k_i + 1), input_.shape[2], k_i * k_i).unfold(dimension=1, size=k_k, step=1).reshape(input_.shape[0] - k_i + 1, input_.shape[1] - k_i + 1, input_.shape[2] - k_k + 1, k_i, k_i, k_k)
        values = (slices.reshape(scene_occ.shape[0] * scene_occ.shape[1] * scene_occ.shape[2], k_i, k_j, k_k) * kernal).reshape(scene_occ.shape[0] * scene_occ.shape[1] * scene_occ.shape[2], k_i * k_j * k_k)
        values = (values == 0) * 5.0 + values
        scene_sdf = torch.min(values, dim=-1)[0].reshape(scene_occ.shape).numpy()
    scene_sdf[scene_occ == True] = 0.0
    return scene_sdf

def compute_sdf_kernal(use_cuda=False):
    import torch
    x = torch.arange(10 + 1)
    y = torch.arange(10 + 1)
    z = torch.arange(10 * 5 + 1)
    z_scaling = torch.tensor([1.0, 1.0, 0.2])
    center = torch.tensor([[5.0, 5.0, 25.0]])
    grid_x, grid_y, grid_z = torch.meshgrid(x, y, z)
    grid_pts = torch.cat((grid_x.reshape(-1, 1), grid_y.reshape(-1, 1), grid_z.reshape(-1, 1)), dim=-1).unsqueeze(1).unsqueeze(0)
    kernal = torch.max(torch.abs(grid_pts - center) * z_scaling.unsqueeze(0).unsqueeze(1).unsqueeze(2), dim=-1)[0].reshape(11, 11, 10 * 5 + 1)
    kernal = torch.ceil(kernal)
    if use_cuda:
        print('Using CUDA')
        kernal = kernal.cuda()
    return kernal

def find_all_relation_children(examine_spatial_relation, parent, cache_dict):
    children = []
    for relation in examine_spatial_relation:
        if relation[0] == parent and relation[0] not in cache_dict.keys():
            if (relation[1], relation[2]) not in children:
                children.append((relation[1], relation[2]))
            if relation[2] in cache_dict.keys():
                relation_2_children = cache_dict[relation[2]]
                children += relation_2_children
            else:
                relation_2_children, cache_dict = find_all_relation_children(examine_spatial_relation, relation[2], cache_dict)
                children += relation_2_children
    children = list(set(children))
    cache_dict[parent] = children
    return (children, cache_dict)

def enrich_spatial_relation(input_spatial_relation):
    examine_spatial_relation = [relation for relation in input_spatial_relation if relation[1] in ['on', 'inside', 'in']]
    examine_spatial_relation = sorted(examine_spatial_relation, key=lambda x: (x[0], x[1]))
    new_relations = []
    cache_dict = {}
    for parent in list(set([relation[0] for relation in examine_spatial_relation])):
        children, cache_dict = find_all_relation_children(examine_spatial_relation, parent, cache_dict)
        for i in range(len(children)):
            new_relation = (parent, children[i][0], children[i][1])
            if new_relation not in new_relations:
                new_relations.append(new_relation)
    new_relations += [tuple(r) for r in input_spatial_relation if tuple(r) not in new_relations]
    return new_relations


def experiment_config(split, model):
    if split not in ('seen', 'unseen') or model not in ('gpt4o', 'gpt6'):
        raise ValueError('Unknown dataset/model configuration')
    import json
    constraints = json.loads((ROOT / 'constraints_index.json').read_text())[split + '_' + model]
    return {
        'sequence': 'test_more_concave_v5.npy' if split == 'seen' else 'vl_tree_exp_unseen_objects/test_more_concave_v1.npy',
        'object_groups': ['processed_oop_objects', 'phase_2_gen_worse_meshes', 'phase_3_gen_worse_meshes'] if split == 'seen' else ['vl_tree_exp_unseen_objects/processed_121_objects'],
        'constraints': constraints,
        'default_cases': 50 if split == 'seen' else 200,
        'image_dir': 'vis_imgs_' + split + '_' + model,
    }

def main():
    import time
    import copy
    parser = argparse.ArgumentParser()
    parser.add_argument('--disp', default=False, type=str2bool)
    parser.add_argument('--use_vlm', default=True, type=str2bool)
    parser.add_argument('--tag', default='hard', choices=['hard', 'simple'])
    parser.add_argument('--split', default='seen', choices=['seen', 'unseen'])
    parser.add_argument('--model', default='gpt4o', choices=['gpt4o', 'gpt6'])
    parser.add_argument('--data_split', default='test', choices=['train', 'test'])
    parser.add_argument('--part_case', default=None, type=int)
    parser.add_argument('--part_id', default=0, type=int)
    parser.add_argument('--case_start', default=None, type=int)
    parser.add_argument('--buffer', default=3, type=int)
    parser.add_argument('--tree_topk', default=1, type=int)
    parser.add_argument('--network_candidates', default=400, type=int, choices=range(1, 4097), metavar='1..4096')
    parser.add_argument('--no_vlm_order', choices=['random', 'original'], default='random')
    parser.add_argument('--random_seed', default=0, type=int)
    parser.add_argument('--edge_d', default=3, type=int)
    parser.add_argument('--alpha', default=1.4, type=float)
    parser.add_argument('--down_sample', default=True, type=str2bool)
    parser.add_argument('--record', default=False, type=str2bool)
    parser.add_argument('--output_csv', default=None)
    parser.add_argument('--record_training_data', default=False, type=str2bool)
    parser.add_argument('--checkpoint', default=str(ROOT / 'hrl_trained_checkpoints/250406-235602-phase3/checkpoint_epoch_30.pth'))
    args = parser.parse_args()
    config = experiment_config(args.split, args.model)
    if args.part_case is None:
        args.part_case = config['default_cases']
    if args.output_csv is not None:
        args.output_csv = str(Path(args.output_csv).resolve())
    args.checkpoint = str(Path(args.checkpoint).resolve())
    os.chdir(ROOT)
    from i2pack_validate_unseen import validate_cases
    start = args.part_case * args.part_id if args.case_start is None else args.case_start
    if args.split == 'unseen':
        validate_cases(start, args.part_case, args.use_vlm, require_cache=True)
    if not args.down_sample:
        parser.error('This Tree entry point requires --down_sample true')
    if args.split == 'unseen' and args.record_training_data:
        parser.error('This entry point is for unseen evaluation only')
    global network1
    network1 = torch.nn.DataParallel(UNet4(64, obj_in_chan=6).cuda())
    network1.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=False)['model'])
    print('Checkpoint:', args.checkpoint, flush=True)
    if args.tree_topk < 1:
        parser.error('--tree_topk must be positive')
    case_start = args.part_case * args.part_id if args.case_start is None else args.case_start
    case_ids = range(case_start, case_start + args.part_case)
    global edge_d, alpha
    edge_d = args.edge_d
    alpha = args.alpha
    print('Spatial emphasis edge_d:', edge_d, 'alpha:', alpha, flush=True)
    multiprocessing.freeze_support()
    vis_rand_colors = np.load('vis_rand_colors.npy')
    import csv
    mode = 'vlm' if args.use_vlm else 'no_vlm'
    csvname = f'results/I2Pack_{args.split}_{args.model}_{mode}_{args.part_case}_part_{args.part_id}.csv'
    if args.output_csv is not None:
        csvname = args.output_csv
    if args.record:
        Path(csvname).parent.mkdir(parents=True, exist_ok=True)
        if not os.path.isfile(csvname):
            with open(csvname, 'w', newline='') as f:
                fieldnames = ['packing_case_id', 'packed_volume', 'success_cnt', 'success_rate', 'compactness', 'pyramidality', 'time_per_obj', 'stability']
                if args.split == 'unseen':
                    fieldnames = ['packed_volume_rate', 'total_object_volume_m3'] + fieldnames
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for c_ in range(2000):
                    writer.writerow({'packing_case_id': c_, 'packed_volume': None, 'success_rate': None, 'compactness': None, 'pyramidality': None, 'success_cnt': None, 'time_per_obj': None, 'stability': None})
    if args.record:
        with open(csvname, newline='') as f:
            completed_cases = {int(row['packing_case_id']) for row in csv.DictReader(f) if row['stability'] != ''}
        case_ids = [case_id for case_id in case_ids if case_id not in completed_cases]
    if args.record_training_data and args.data_split == 'test':
        print('Dataset should be training')
        import pdb
        pdb.set_trace()
    dataset_tag = args.tag
    dataset_dir = './oop_objects/'
    dataset_filename = config['sequence']
    dataset_dict = np.load(os.path.join(dataset_dir, dataset_filename), allow_pickle=True).item()
    avg_compactness = 0.0
    avg_pyramidality = 0.0
    avg_success_cnt = 0.0
    avg_stability = 0.0
    avg_time = 0.0
    initialize_packing(args.disp)
    global init_scene_top_down
    init_scene_top_down = get_current_scene_state(args)
    init_scene_sdf = np.ones((init_scene_top_down.shape[0], init_scene_top_down.shape[1], 150)) * 6.0
    for sdf_step in range(0, 6):
        init_scene_sdf[sdf_step:init_scene_sdf.shape[0] - sdf_step, sdf_step:init_scene_sdf.shape[1] - sdf_step, sdf_step * 5:init_scene_sdf.shape[2]] = sdf_step
    pre_load_obj_occs = {}
    group_names = {}
    needed_objects = {name for case_id in case_ids for name in dataset_dict[str(case_id)]['list_object_names'][:25]}
    for obj_group in config['object_groups']:
        group_dir = os.path.join(dataset_dir, obj_group)
        if not os.path.isdir(group_dir):
            continue
        for obj_name_ in os.listdir(group_dir):
            if obj_name_ not in needed_objects:
                continue
            obj_name = obj_group + '/' + obj_name_
            voxel_dict_name = os.path.join(dataset_dir, obj_name, 'voxel_dict.npy')
            if not os.path.isfile(voxel_dict_name):
                raise FileNotFoundError(voxel_dict_name)
            group_names[obj_name_] = obj_group
    missing_objects = needed_objects - group_names.keys()
    if missing_objects:
        raise FileNotFoundError(f'Missing object data: {sorted(missing_objects)}')
    case_cnt = 0
    global scene_top_down, scene_occ, scene_sdf, list_obj_occs
    kernal = compute_sdf_kernal().cuda()
    import json
    with open(ROOT / config['constraints']['new_index'], 'r') as f:
        ordered_index_all = json.load(f)
    with open(ROOT / config['constraints']['partial_order'], 'r') as f:
        partial_order_all = json.load(f)
    with open(ROOT / config['constraints']['spatial_relation'], 'r') as f:
        spatial_relation_all = json.load(f)
    for case_id in case_ids:
        if args.record_training_data:
            save_dict_dir = 'train_data_oop_diverse_phase3_no_gen'
            if not os.path.isdir(save_dict_dir):
                os.makedirs(save_dict_dir)
            if args.record_training_data and os.path.isfile(os.path.join(save_dict_dir, 'case_id' + str(case_id).zfill(5)) + '.npy'):
                continue
        if args.record:
            with open(csvname, 'r') as f:
                data = [row for row in csv.DictReader(f)]
                if data[case_id]['stability'] != '':
                    continue
        pre_load_obj_occs = {}
        reset_packing()
        print('********************Testing', case_id, '********************')
        success_cnt = 0
        stable_cnt = 0
        packed_cnt = 0.0
        time_cnt = 0.0
        last_scene_top_down = None
        bbox_decrease_tuples = []
        all_obj_occs = []
        all_obj_vols = []
        list_history = []
        for obj_id in range(25):
            obj_name = dataset_dict[str(case_id)]['list_object_names'][obj_id]
            group_name = group_names[obj_name]
            obj_name = group_name + '/' + obj_name
            obj_scale = dataset_dict[str(case_id)]['list_object_scales'][obj_id]
            if obj_name not in pre_load_obj_occs:
                pre_load_obj_occs[obj_name] = np.load(os.path.join(dataset_dir, obj_name, 'voxel_dict.npy'), allow_pickle=True).item()
            obj_occs = copy.deepcopy(pre_load_obj_occs[obj_name])
            obj_occs = scale_the_object(args, obj_occs, obj_scale)
            obj_bbounds = obj_occs['rx_0_ry_0_rz_0_bounds']
            obj_occs['obj_name'] = obj_name
            all_obj_occs.append(obj_occs)
            all_obj_vols.append((obj_bbounds[1][0] - obj_bbounds[0][0]) * (obj_bbounds[1][1] - obj_bbounds[0][1]) * (obj_bbounds[1][2] - obj_bbounds[0][2]))
        if args.use_vlm:
            ordered_index = ordered_index_all[case_id]
            print('ordered_index:', ordered_index)
            spatial_relation = spatial_relation_all[case_id]
            spatial_relation = [relation for relation in spatial_relation if not relation[0] == relation[2]]
            partial_order = partial_order_all[case_id]
            print('partial order', partial_order)
            print('spatial relation', spatial_relation)
            spatial_relation = enrich_spatial_relation(spatial_relation)
            print('enriched spatial relation', spatial_relation)
        else:
            ordered_index = list(range(25))
            if args.no_vlm_order == 'random':
                random.Random(args.random_seed + case_id).shuffle(ordered_index)
            print(args.no_vlm_order + ' ordered_index:', ordered_index)
            spatial_relation = []
            partial_order = [(ordered_index[i], ordered_index[i + 1]) for i in range(24)]
        for obj_id_ in range(25):
            obj_id = ordered_index[obj_id_]
            bbox_decrease_tuples.append((obj_id, all_obj_vols[obj_id]))
        packed_scene_obj_ids = []
        while len(bbox_decrease_tuples) > 0:
            scene_top_down = get_current_scene_state(args)
            if last_scene_top_down is None:
                last_scene_top_down = np.zeros(scene_top_down.shape)
                scene_occ = np.zeros((scene_top_down.shape[0], scene_top_down.shape[1], 150))
                scene_sdf = np.minimum(construct_sdf(scene_occ, kernal, True), init_scene_sdf)
            previous_occ = scene_occ.astype(bool).copy()
            last_scene_top_down, scene_occ = update_scene_occ(last_scene_top_down, scene_top_down, scene_occ)
            fft_start_time = time.time()
            occupied_now = scene_occ.astype(bool)
            if np.any(previous_occ & ~occupied_now):
                scene_sdf = np.minimum(construct_sdf(scene_occ, kernal, True), init_scene_sdf)
            else:
                scene_sdf = add_occupancy_sdf(scene_sdf, occupied_now & ~previous_occ)
            if args.buffer == 0:
                list_obj_ids = [bbox_decrease_tuples[0][0]]
                list_obj_occs = [all_obj_occs[bbox_decrease_tuples[0][0]]]
            else:
                list_obj_ids = []
                list_obj_occs = []
                for i_buffer in range(max(1, min(args.buffer, len(bbox_decrease_tuples)))):
                    list_obj_ids.append(bbox_decrease_tuples[i_buffer][0])
                    list_obj_occs.append(all_obj_occs[bbox_decrease_tuples[i_buffer][0]])
            best_node, time_used = ppn_tree_packing(args, scene_top_down, scene_occ, scene_sdf, packed_cnt, list_obj_occs, list_obj_ids, partial_order, spatial_relation, list_history)
            if best_node is None:
                obj_id = list_obj_ids[0]
                obj_name = dataset_dict[str(case_id)]['list_object_names'][obj_id]
                group_name = group_names[obj_name]
                obj_name = group_name + '/' + obj_name
                print('Pass', list_obj_ids[0], bbox_decrease_tuples[0][0], obj_name)
                del bbox_decrease_tuples[0]
            else:
                is_first = True
                packed_best_is = []
                for idx in range(len(best_node.list_of_object_info)):
                    best_i_object = best_node.list_of_object_info[idx]['i_object']
                    best_rx = best_node.list_of_placements[idx]['placement'][0]
                    best_ry = best_node.list_of_placements[idx]['placement'][1]
                    best_rz = best_node.list_of_placements[idx]['placement'][2]
                    best_i = best_node.list_of_placements[idx]['placement'][3]
                    best_j = best_node.list_of_placements[idx]['placement'][4]
                    best_z = best_node.list_of_placements[idx]['placement'][5]
                    pack_obj_volume = best_node.list_of_object_info[idx]['volume']
                    if not is_first:
                        quick_scene_top_down = get_current_scene_state(args)
                        slice_depths = quick_scene_top_down[best_i:best_i + best_node.list_of_object_info[idx]['top_down'].shape[0], best_j:best_j + best_node.list_of_object_info[idx]['top_down'].shape[1]]
                        obj_bottom_up = best_node.list_of_object_info[idx]['bottom_up']
                        obj_top_down = best_node.list_of_object_info[idx]['top_down']
                        deepest_z = max((slice_depths - obj_bottom_up).max(), 0)
                        if deepest_z > best_z:
                            print('adjust z from', best_z, 'to', deepest_z)
                            best_z = deepest_z
                        if best_z + obj_top_down.max() > 150:
                            print('Skip when trying to pack', list_obj_ids[best_i_object], 'due to z')
                            continue
                    obj_occs = list_obj_occs[best_i_object]
                    obj_id = list_obj_ids[best_i_object]
                    success_cnt += 1
                    packed_cnt += pack_obj_volume
                    print('packed_cnt', packed_cnt)
                    if is_first:
                        time_cnt += time_used
                    obj_bbounds = obj_occs['rx_' + str(best_rx) + '_ry_' + str(best_ry) + '_rz_' + str(best_rz) + '_bounds']
                    if args.down_sample:
                        position_ratio = 0.4 / 50
                        depth_ratio = 0.4 / 200
                    obj_pose = ([0.5 - 0.2 - obj_bbounds[0][0] + best_i * position_ratio, 0 - 0.2 - obj_bbounds[0][1] + best_j * position_ratio, 0 - obj_bbounds[0][2] + best_z * depth_ratio + 0.006], p.getQuaternionFromEuler([np.pi / 2 * best_rx, np.pi / 2 * best_ry, np.pi / 4 * best_rz]))
                    is_first = False
                    obj_name = dataset_dict[str(case_id)]['list_object_names'][obj_id]
                    group_name = group_names[obj_name]
                    obj_name = group_name + '/' + obj_name
                    obj_scale = dataset_dict[str(case_id)]['list_object_scales'][obj_id]
                    obj_color = vis_rand_colors[obj_id]
                    scene_obj_id = insert_an_object(dataset_tag, obj_name, obj_pose, obj_scale, obj_occs['mesh_volume'], obj_color)
                    packed_scene_obj_ids.append(scene_obj_id)
                    pre_pose, pre_orien = p.getBasePositionAndOrientation(packed_scene_obj_ids[-1])
                    pre_orien = p.getEulerFromQuaternion(pre_orien)
                    pre_pose = np.array(pre_pose)
                    pre_orien = np.array(pre_orien)
                    pre_pose[2] -= 0.01
                    for _ in range(200):
                        p.stepSimulation()
                    curr_pos, curr_quater = p.getBasePositionAndOrientation(packed_scene_obj_ids[-1])
                    curr_euler = p.getEulerFromQuaternion(curr_quater)
                    curr_euler = np.array(curr_euler)
                    curr_pos = np.array(curr_pos)
                    if np.linalg.norm(pre_pose - curr_pos) < 0.02 and (abs(curr_euler.dot(pre_orien) - np.linalg.norm(curr_euler) * np.linalg.norm(pre_orien) < 0.0001) or curr_euler.dot(pre_orien) / (np.linalg.norm(curr_euler) * np.linalg.norm(pre_orien)) > np.cos(np.pi / 6)):
                        stable_cnt += 1
                    elif np.linalg.norm(pre_pose - curr_pos) < 0.02:
                        print('diff', curr_euler.dot(pre_orien) / (np.linalg.norm(curr_euler) * np.linalg.norm(pre_orien)), np.pi * 2 / 3)
                        print('Orien', pre_orien, 'v.s.', curr_euler)
                    else:
                        print('Pose', pre_pose, 'v.s.', curr_pos)
                    print('Cnt', success_cnt, 'ID', list_obj_ids[best_i_object], 'Name', obj_name, 'Scale', obj_scale, 'Stable', stable_cnt, 'Best Pose', best_rx, best_ry, best_rz, best_i, best_j, best_z)
                    obj_top_down = best_node.list_of_object_info[idx]['top_down']
                    obj_sizes = [obj_top_down.shape[0], obj_top_down.shape[1], obj_top_down.max()]
                    list_history.append([list_obj_ids[best_i_object], (best_rx, best_ry, best_rz), (best_i, best_i + obj_top_down.shape[0], best_j, best_j + obj_top_down.shape[1], best_z, best_z + obj_sizes[2])])
                    packed_best_is.append(best_i_object)
                sorted_best_is = sorted(packed_best_is, reverse=True)
                for best_i_object in sorted_best_is:
                    del bbox_decrease_tuples[best_i_object]
        input_args_down_sample = args.down_sample
        args.down_sample = True
        scene_top_down = get_current_scene_state(args)
        args.down_sample = input_args_down_sample
        avg_compactness = (avg_compactness * case_cnt + packed_cnt / ((scene_top_down - init_scene_top_down).max() / 150 * 0.3 * 0.4 * 0.4)) / (case_cnt + 1)
        avg_pyramidality = (avg_pyramidality * case_cnt + packed_cnt / ((scene_top_down - init_scene_top_down).sum() / 150 * 0.3 / 50 * 0.4 / 50 * 0.4)) / (case_cnt + 1)
        avg_success_cnt = (avg_success_cnt * case_cnt + success_cnt) / (case_cnt + 1)
        avg_stability = (avg_stability * case_cnt + stable_cnt / success_cnt) / (case_cnt + 1)
        avg_time = (avg_time * case_cnt + time_cnt / success_cnt) / (case_cnt + 1)
        case_cnt += 1
        if args.disp:
            from PIL import Image
            width, height, rgbImg, depthImg, segImg = p.getCameraImage(640, 480)
            rgbImg = np.array(rgbImg).reshape(height, width, 4)
            rgbImg = rgbImg[:, :, :3]
            img = Image.fromarray(rgbImg)
            os.makedirs(config['image_dir'], exist_ok=True)
            img.save(os.path.join(config['image_dir'], 'case_oop_' + str(case_id).zfill(5) + '.png'))
        if args.disp:
            from PIL import Image
            viewMatrix = p.computeViewMatrix(cameraEyePosition=[0.5, 0, 2.9], cameraTargetPosition=[0.5, 0, 0], cameraUpVector=[1, 0, 0])
            projectionMatrix = p.computeProjectionMatrixFOV(fov=10.0, aspect=1.0, nearVal=0.1, farVal=2.9)
            width, height, rgbImg, depthImg, segImg = p.getCameraImage(width=250, height=250, viewMatrix=viewMatrix, projectionMatrix=projectionMatrix)
            rgbImg = np.array(rgbImg).reshape(height, width, 4)
            rgbImg = rgbImg[:, :, :3]
            img = Image.fromarray(rgbImg)
            os.makedirs(config['image_dir'] + '_25', exist_ok=True)
            tmp_compactness = packed_cnt / ((scene_top_down - init_scene_top_down).max() / 150 * 0.3 * 0.4 * 0.4)
            tmp_num = success_cnt
            img.save(os.path.join(config['image_dir'] + '_25', 'case_oop_' + str(case_id).zfill(5) + '_cnt_' + str(tmp_num) + '_compactness_' + str(tmp_compactness) + '.png'))
        print('Packed Volume (m^3)', packed_cnt)
        print('Average Compactness', avg_compactness)
        print('Average Pyramidality', avg_pyramidality)
        print('Average Success No.', avg_success_cnt)
        print('Average Stability', avg_stability)
        print('Average Time', avg_time)
        if args.record:
            with open(csvname, newline='') as f:
                data = [row for row in csv.DictReader(f)]
                if args.split == 'unseen':
                    data[case_id]['total_object_volume_m3'] = sum((obj['mesh_volume'] for obj in all_obj_occs))
                    data[case_id]['packed_volume_rate'] = packed_cnt / data[case_id]['total_object_volume_m3']
                data[case_id]['packed_volume'] = packed_cnt
                data[case_id]['success_cnt'] = success_cnt
                data[case_id]['success_rate'] = success_cnt / 25
                data[case_id]['compactness'] = packed_cnt / ((scene_top_down - init_scene_top_down).max() / 150 * 0.3 * 0.4 * 0.4)
                data[case_id]['pyramidality'] = packed_cnt / ((scene_top_down - init_scene_top_down).sum() / 150 * 0.3 / 50 * 0.4 / 50 * 0.4)
                data[case_id]['time_per_obj'] = time_cnt / success_cnt
                data[case_id]['stability'] = stable_cnt / success_cnt
                header = data[0].keys()
            with open(csvname, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=header)
                writer.writeheader()
                writer.writerows(data)
if __name__ == '__main__':
    main()
