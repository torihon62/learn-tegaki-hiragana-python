import os
import cv2
import numpy as np
import random
import time

# --- 設定 ---
INPUT_DIR = 'train_data'  # 元画像が入っているディレクトリ
OUTPUT_DIR = 'train_data' # 生成した画像を出力するディレクトリ (同じでOK)
NUM_AUGMENTATIONS_PER_IMAGE = 1  # 1枚の元画像から生成する画像の数

# 変換のパラメータ
ROTATION_RANGE = 5      # 回転の範囲 (±度)
WIDTH_SHIFT_RANGE = 0.1  # 横方向の移動範囲 (画像の幅に対する割合)
HEIGHT_SHIFT_RANGE = 0.1 # 縦方向の移動範囲 (画像の高さに対する割合)
ZOOM_RANGE = 0.1         # ズームの範囲 (1.0 ± ZOOM_RANGE)

def augment_image(image):
    """1枚の画像にランダムな変形を加えて返す"""
    rows, cols = image.shape[:2]

    # 1. 回転
    angle = random.uniform(-ROTATION_RANGE, ROTATION_RANGE)
    M_rot = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
    img_aug = cv2.warpAffine(image, M_rot, (cols, rows), borderValue=255)

    # 2. 移動
    tx = random.uniform(-WIDTH_SHIFT_RANGE, WIDTH_SHIFT_RANGE) * cols
    ty = random.uniform(-HEIGHT_SHIFT_RANGE, HEIGHT_SHIFT_RANGE) * rows
    M_trans = np.float32([[1, 0, tx], [0, 1, ty]])
    img_aug = cv2.warpAffine(img_aug, M_trans, (cols, rows), borderValue=255)

    # 3. ズーム
    zoom_factor = random.uniform(1.0 - ZOOM_RANGE, 1.0 + ZOOM_RANGE)
    new_w, new_h = int(cols * zoom_factor), int(rows * zoom_factor)
    img_zoomed = cv2.resize(img_aug, (new_w, new_h))

    # 新しい白紙のキャンバスを作成し、ズームした画像を中央に配置
    background = np.full((rows, cols), 255, dtype=np.uint8)

    if zoom_factor > 1.0: # 拡大した場合、中央を切り抜く
        # 拡大後の画像から中央部分を切り抜くための開始座標を計算
        start_y = (new_h - rows) // 2
        start_x = (new_w - cols) // 2
        # 正しく中央を切り抜く
        background = img_zoomed[start_y:start_y + rows, start_x:start_x + cols]
    else: # 縮小した場合、キャンバスに貼り付ける
        # 縮小後の画像を中央に配置するための開始座標を計算
        x_offset = (cols - new_w) // 2
        y_offset = (rows - new_h) // 2
        background[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = img_zoomed

    return background

def main():
    """メイン処理"""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    try:
        all_files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.png')]
    except FileNotFoundError:
        print(f"エラー: ディレクトリ '{INPUT_DIR}' が見つかりません。")
        return

    if not all_files:
        print(f"エラー: {INPUT_DIR} 内に .png 画像ファイルが見つかりませんでした。")
        return

    total_generated = 0
    for filename in all_files:
        # 既に水増しされた画像はスキップ
        if '_aug_' in filename:
            continue

        image_path = os.path.join(INPUT_DIR, filename)
        original_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if original_image is None:
            print(f"警告: 画像 '{filename}' を読み込めませんでした。スキップします。")
            continue

        print(f"'{filename}' から画像を生成中...")
        base_name, extension = os.path.splitext(filename)

        for i in range(NUM_AUGMENTATIONS_PER_IMAGE):
            augmented_image = augment_image(original_image)
            # ユニークなファイル名を生成 (例: あ_001_aug_167..._0.png)
            timestamp = int(time.time() * 1000)
            new_filename = f"{base_name}_aug_{timestamp}_{i}{extension}"
            output_path = os.path.join(OUTPUT_DIR, new_filename)
            cv2.imwrite(output_path, augmented_image)
            total_generated += 1

    print(f"\n完了！合計 {total_generated} 枚の画像を生成しました。")

if __name__ == '__main__':
    main()