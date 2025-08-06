import os
import glob
import argparse
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
import multiprocessing as mp
from tqdm import tqdm
from collections import defaultdict


def load_pose_data(pose_dir):
    """指定フォルダ内のmeta.matファイルを全て読み込む"""
    # 直接指定されたディレクトリ内のファイルを検索
    mat_files = sorted(glob.glob(os.path.join(pose_dir, '*-meta.mat')))

    # ファイルが見つからない場合、サブディレクトリを検索
    if not mat_files:
        # data/*/ パターンでサブディレクトリを検索
        subdir_pattern = os.path.join(pose_dir, 'data', '*')
        subdirs = sorted(glob.glob(subdir_pattern))

        for subdir in subdirs:
            if os.path.isdir(subdir):
                subdir_files = sorted(glob.glob(
                    os.path.join(subdir, '*-meta.mat')))
                mat_files.extend(subdir_files)

    return mat_files


def load_box_data(pose_dir):
    """指定フォルダ内のbox.txtファイルを全て読み込む"""
    box_files = sorted(glob.glob(os.path.join(pose_dir, '*-box.txt')))

    # ファイルが見つからない場合、サブディレクトリを検索
    if not box_files:
        subdir_pattern = os.path.join(pose_dir, 'data', '*')
        subdirs = sorted(glob.glob(subdir_pattern))

        for subdir in subdirs:
            if os.path.isdir(subdir):
                subdir_files = sorted(glob.glob(
                    os.path.join(subdir, '*-box.txt')))
                box_files.extend(subdir_files)

    return box_files


def parse_box_file(box_file_path):
    """box.txtファイルを解析して物体IDとフレーム番号の対応を取得"""
    objects_in_frame = {}
    try:
        with open(box_file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 1:
                        object_id = parts[0]  # 物体ID (例: 002_master_chef_can)
                        objects_in_frame[object_id] = True
    except Exception as e:
        print(f"Error reading box file {box_file_path}: {e}")

    return objects_in_frame


def process_single_file_with_objects(args):
    """単一ファイルの姿勢情報を物体ごとに抽出"""
    mat_path, box_path = args
    object_poses = defaultdict(dict)

    try:
        # box.txtファイルから物体IDを取得
        objects_in_frame = parse_box_file(box_path)

        # meta.matファイルから姿勢情報を取得
        meta = scipy.io.loadmat(mat_path)
        poses = meta['poses']  # shape: (3, 4, N)

        if poses.ndim != 3:
            return dict(object_poses)

        # 各物体の姿勢を抽出
        for i in range(poses.shape[2]):
            R_mat = poses[:, :3, i]
            t_vec = poses[:, 3, i]

            r = R.from_matrix(R_mat)
            rpy = r.as_euler('xyz', degrees=False)  # Roll, Pitch, Yaw (rad)

            # 物体IDを取得（posesの順序はbox.txtの順序と対応）
            if i < len(objects_in_frame):
                object_ids = list(objects_in_frame.keys())
                if i < len(object_ids):
                    object_id = object_ids[i]
                    if object_id not in object_poses:
                        object_poses[object_id] = {'translations': [], 'rotations': []}
                    object_poses[object_id]['translations'].append(t_vec)
                    object_poses[object_id]['rotations'].append(rpy)

    except Exception as e:
        print(f"Error processing {mat_path}: {e}")

    return dict(object_poses)


def extract_rot_trans_by_object(mat_files, box_files, n_processes=None):
    """物体ごとの姿勢情報を抽出（並列処理）"""
    if n_processes is None:
        n_processes = mp.cpu_count()

    # matファイルとboxファイルを対応付ける
    file_pairs = []
    for mat_file in mat_files:
        # 対応するboxファイルを探す
        base_name = os.path.splitext(os.path.basename(mat_file))[0]
        base_name = base_name.replace('-meta', '')
        box_file = os.path.join(os.path.dirname(mat_file),
                                f"{base_name}-box.txt")

        if os.path.exists(box_file):
            file_pairs.append((mat_file, box_file))
        else:
            print(f"Warning: No corresponding box file found for {mat_file}")

    print(f"Processing {len(file_pairs)} file pairs with "
          f"{n_processes} processes...")

    # 並列処理でファイルを処理
    with mp.Pool(processes=n_processes) as pool:
        results = list(tqdm(
            pool.imap(process_single_file_with_objects, file_pairs),
            total=len(file_pairs),
            desc="Processing files",
            unit="file"
        ))

    # 結果を物体ごとに統合
    all_object_poses = defaultdict(dict)

    print("Merging results by object...")
    for object_poses in tqdm(results, desc="Merging data", unit="file"):
        for object_id, poses in object_poses.items():
            if object_id not in all_object_poses:
                all_object_poses[object_id] = {'translations': [], 'rotations': []}
            all_object_poses[object_id]['translations'].extend(
                poses['translations'])
            all_object_poses[object_id]['rotations'].extend(
                poses['rotations'])

    # numpy配列に変換
    for object_id in all_object_poses:
        all_object_poses[object_id]['translations'] = np.array(
            all_object_poses[object_id]['translations'])
        all_object_poses[object_id]['rotations'] = np.array(
            all_object_poses[object_id]['rotations'])

    print(f"Processed {len(all_object_poses)} objects:")
    for object_id, poses in all_object_poses.items():
        print(f"  {object_id}: {len(poses['translations'])} samples")

    return dict(all_object_poses)


def plot_histograms_by_object(object_poses, save_dir=None):
    """物体ごとのヒストグラムを描画（translationの横軸を全物体で統一）"""
    n_objects = len(object_poses)

    if n_objects == 0:
        print("No object data to plot")
        return

    # translation全体のmin/maxを求める
    all_trans = [poses['translations'] for poses in object_poses.values() if len(poses['translations']) > 0]
    if not all_trans:
        print("No translation data to plot")
        return
    all_trans = np.concatenate(all_trans, axis=0)
    min_x, max_x = np.min(all_trans[:, 0]), np.max(all_trans[:, 0])
    min_y, max_y = np.min(all_trans[:, 1]), np.max(all_trans[:, 1])
    min_z, max_z = np.min(all_trans[:, 2]), np.max(all_trans[:, 2])
    bins_x = np.linspace(min_x, max_x, 31)
    bins_y = np.linspace(min_y, max_y, 31)
    bins_z = np.linspace(min_z, max_z, 31)

    for object_id, poses in object_poses.items():
        if len(poses['translations']) == 0:
            continue
        plt.figure(figsize=(12, 5))
        # 平行移動のヒストグラム
        plt.subplot(1, 2, 1)
        plt.hist(poses['translations'][:, 0], bins=bins_x, alpha=0.7, label='X', color='red')
        plt.hist(poses['translations'][:, 1], bins=bins_y, alpha=0.7, label='Y', color='green')
        plt.hist(poses['translations'][:, 2], bins=bins_z, alpha=0.7, label='Z', color='blue')
        plt.title(f"Translation Histogram - {object_id}")
        plt.xlabel("Translation [mm]")
        plt.ylabel("Frequency")
        plt.legend()
        # 回転角のヒストグラム
        plt.subplot(1, 2, 2)
        plt.hist(poses['rotations'][:, 0], bins=30, alpha=0.7, 
                 label='Roll', color='blue')
        plt.hist(poses['rotations'][:, 1], bins=30, alpha=0.7, 
                 label='Pitch', color='orange')
        plt.hist(poses['rotations'][:, 2], bins=30, alpha=0.7, 
                 label='Yaw', color='purple')
        plt.title(f"Rotation Angle Histogram - {object_id}")
        plt.xlabel("Rotation Angle [rad]")
        plt.ylabel("Frequency")
        plt.legend()
        plt.tight_layout()
        if save_dir:
            safe_object_id = object_id.replace('/', '_').replace('\\', '_')
            save_path = os.path.join(save_dir, f"{safe_object_id}_histogram.png")
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Histogram saved to: {save_path}")
        else:
            plt.show()
        plt.close()


def plot_combined_histograms(object_poses, save_path=None):
    """全物体のヒストグラムを1つの図にまとめて描画"""
    n_objects = len(object_poses)

    if n_objects == 0:
        print("No object data to plot")
        return

    # 物体ごとに色を割り当て
    colors = plt.cm.tab10(np.linspace(0, 1, n_objects))

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 平行移動のヒストグラム（X軸）
    for i, (object_id, poses) in enumerate(object_poses.items()):
        if len(poses['translations']) > 0:
            axes[0, 0].hist(poses['translations'][:, 0], bins=30, alpha=0.7,
                           label=object_id, color=colors[i])
    axes[0, 0].set_title("Translation X Histogram")
    axes[0, 0].set_xlabel("Translation X [mm]")
    axes[0, 0].set_ylabel("Frequency")
    axes[0, 0].legend()

    # 平行移動のヒストグラム（Y軸）
    for i, (object_id, poses) in enumerate(object_poses.items()):
        if len(poses['translations']) > 0:
            axes[0, 1].hist(poses['translations'][:, 1], bins=30, alpha=0.7,
                           label=object_id, color=colors[i])
    axes[0, 1].set_title("Translation Y Histogram")
    axes[0, 1].set_xlabel("Translation Y [mm]")
    axes[0, 1].set_ylabel("Frequency")
    axes[0, 1].legend()

    # 平行移動のヒストグラム（Z軸）
    for i, (object_id, poses) in enumerate(object_poses.items()):
        if len(poses['translations']) > 0:
            axes[1, 0].hist(poses['translations'][:, 2], bins=30, alpha=0.7,
                           label=object_id, color=colors[i])
    axes[1, 0].set_title("Translation Z Histogram")
    axes[1, 0].set_xlabel("Translation Z [mm]")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].legend()

    # 回転角のヒストグラム（Yaw）
    for i, (object_id, poses) in enumerate(object_poses.items()):
        if len(poses['rotations']) > 0:
            axes[1, 1].hist(poses['rotations'][:, 2], bins=30, alpha=0.7,
                           label=object_id, color=colors[i])
    axes[1, 1].set_title("Rotation Yaw Histogram")
    axes[1, 1].set_xlabel("Rotation Yaw [rad]")
    axes[1, 1].set_ylabel("Frequency")
    axes[1, 1].legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Combined histogram saved to: {save_path}")
    else:
        plt.show()

    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='YCB-Video pose histogram analyzer')
    parser.add_argument('--data_dir', '-d', type=str, required=True,
                        help='Path to directory containing meta.mat files '
                             '(e.g., data1/data/0001)')
    parser.add_argument('--processes', '-p', type=int, 
                        default=mp.cpu_count(),
                        help=f'Number of parallel processes '
                             f'(default: {mp.cpu_count()})')
    parser.add_argument('--output', '-o', type=str, 
                        default='pose_histogram.png',
                        help='Output image file path (default: pose_histogram.png)')
    parser.add_argument('--output_dir', type=str, 
                        default='object_histograms',
                        help='Output directory for individual object histograms '
                             '(default: object_histograms)')
    parser.add_argument('--individual', '-i', action='store_true',
                        help='Generate individual histograms for each object')
    parser.add_argument('--show', '-s', action='store_true',
                        help='Show plot in addition to saving (default: save only)')
    args = parser.parse_args()

    mat_files = load_pose_data(args.data_dir)
    if not mat_files:
        print(f"No meta.mat files found in {args.data_dir}")
        return

    box_files = load_box_data(args.data_dir)
    if not box_files:
        print(f"No box.txt files found in {args.data_dir}")
        # 物体ごとのヒストグラムを描画するために、空の辞書を渡す
        object_poses = {}
    else:
        object_poses = extract_rot_trans_by_object(mat_files, box_files, 
                                                  args.processes)

    # 保存先のディレクトリを作成
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 個別の物体ヒストグラムを生成
    if args.individual and object_poses:
        if not os.path.exists(args.output_dir):
            os.makedirs(args.output_dir)
        plot_histograms_by_object(object_poses, save_dir=args.output_dir)

    # 統合ヒストグラムを生成
    if args.show:
        plot_combined_histograms(object_poses, save_path=args.output)
    else:
        plot_combined_histograms(object_poses, save_path=args.output)


if __name__ == '__main__':
    main()
