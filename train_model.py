
import os
import cv2
import json
import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import sys

# --- 定数 ---
IMG_SIZE = 48  # 画像サイズ
DATA_DIR = 'train_data' # 学習データが格納されているフォルダ
MODEL_OUTPUT_PATH = 'hiragana_model.onnx' # ONNX形式でモデルを保存
CLASSES_OUTPUT_PATH = 'class_names.json' # クラス名一覧を保存するパス

def load_data(data_dir):
    """
    データセットを読み込み、前処理を行う関数
    ファイル名 (例: 'あ_12345.png') からラベルを抽出する
    """
    images = []
    labels = []
    
    # 全ての画像ファイルを取得
    try:
        all_files = [f for f in os.listdir(data_dir) if f.endswith('.png')]
    except FileNotFoundError:
        print(f"エラー: 学習データフォルダ '{data_dir}' が見つかりません。", file=sys.stderr)
        sys.exit(1)

    if not all_files:
        print(f"エラー: {data_dir} 内に .png 画像ファイルが見つかりませんでした。", file=sys.stderr)
        sys.exit(1)

    # ファイル名からクラス名を抽出し、ソートされた一意のリストを作成
    class_names = sorted(list(set([f.split('_')[0] for f in all_files])))
    
    if not class_names:
        print(f"エラー: ファイル名からクラスを特定できませんでした。ファイル名は '文字_xxxx.png' の形式にしてください。", file=sys.stderr)
        sys.exit(1)

    print(f"クラスを検出しました: {', '.join(class_names)}")
    
    # クラス名とラベル（整数）の対応辞書を作成
    class_to_label = {class_name: i for i, class_name in enumerate(class_names)}

    for image_name in all_files:
        try:
            # ファイル名からラベルを抽出
            class_name = image_name.split('_')[0]
            label = class_to_label[class_name]
            
            image_path = os.path.join(data_dir, image_name)
            # 画像をグレースケールで読み込み
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            
            if img is not None:
                # 画像をリサイズし、正規化
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                images.append(img)
                labels.append(label)
        except IndexError:
            print(f"警告: ファイル名 '{image_name}' は '文字_xxxx.png' の形式ではないため、スキップします。")
            continue

    if not images:
        print(f"エラー: 有効な画像ファイルを読み込めませんでした。")
        return None, None, None

    # NumPy配列に変換
    images = np.array(images, dtype='float32')
    labels = np.array(labels, dtype='int64') # CrossEntropyLossはLong型を期待するため、int64に変更

    # 画像の次元を (枚数, 高さ, 幅, 1) に変更 (グレースケールのため)
    images = np.expand_dims(images, axis=-1)

    # ピクセル値を0-1の範囲に正規化し、色を反転 (白黒反転) させて、Webアプリ側と形式を合わせる
    images = 1.0 - (images / 255.0)
    return images, labels, class_names

class SimpleCNN(nn.Module):
    """
    PyTorchを使用したシンプルなCNNモデル
    """
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.5)
        # 画像サイズから畳み込みとプーリング後のサイズを計算
        # (48 -> 46 -> 23 -> 21 -> 10) -> 10x10x64 = 6400
        self.fc1 = nn.Linear(10 * 10 * 64, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.flatten(out)
        out = self.dropout(out)
        out = self.fc1(out)
        out = nn.functional.relu(out)
        out = self.fc2(out)
        return out

def main():
    """
    メイン処理
    """
    print("--- データ読み込み開始 ---")
    images, labels, class_names = load_data(DATA_DIR)

    print(f"合計 {len(images)} 個の画像を読み込みました。")
    
    # クラス名をJSONファイルとして保存
    with open(CLASSES_OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)
    print(f"クラス名を {CLASSES_OUTPUT_PATH} に保存しました。")

    # PyTorchで扱えるようにTensorに変換
    # (N, H, W, C) -> (N, C, H, W)
    images_tensor = torch.from_numpy(images).permute(0, 3, 1, 2)
    labels_tensor = torch.from_numpy(labels)

    # データを訓練用と検証用に分割
    X_train, X_test, y_train, y_test = train_test_split(
        images_tensor, labels_tensor, test_size=0.2, random_state=42, stratify=labels_tensor
    )

    # PyTorchの標準的なデータセットを作成
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(dataset=train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=32, shuffle=False)

    print(f"訓練データ: {len(train_dataset)}枚, 検証データ: {len(test_dataset)}枚")

    print("\n--- モデル構築開始 ---")
    num_classes = len(class_names)
    model = SimpleCNN(num_classes)
    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("\n--- モデル訓練開始 ---")
    model.train()
    for epoch in range(20):
        for i, (images, labels) in enumerate(train_loader):
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f'Epoch [{epoch+1}/20], Loss: {loss.item():.4f}')

    print("\n--- 訓練完了 ---")

    # --- ONNX形式へのエクスポート ---
    model.eval() # 評価モードに設定
    dummy_input = torch.randn(1, 1, IMG_SIZE, IMG_SIZE) # ダミーの入力データ
    torch.onnx.export(model, dummy_input, MODEL_OUTPUT_PATH,
                      input_names=['input'], output_names=['output'],
                      dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}})
    print(f"モデルをONNX形式で {MODEL_OUTPUT_PATH} にエクスポートしました。")

    print("\n--- 評価 ---")
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        print(f'検証データでの正解率 (Accuracy): {100 * correct / total:.2f} %')

if __name__ == '__main__':
    main()
