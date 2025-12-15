"""
SIMPLE RANDOM FOREST TRAINING - UNTUK DATASET BESAR
Jalankan di terminal: python train_model.py
"""
import pandas as pd
import numpy as np
import pickle
import os
import time
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

print("=" * 70)
print("🤖 HEALTH RISK PREDICTION - MODEL TRAINING")
print("=" * 70)

def main():
    # 1. LOAD DATA
    print("\n📂 1. Loading dataset...")
    try:
        df = pd.read_csv('HealthLifestyleDataset.csv')
        print(f"   ✅ Dataset loaded: {len(df):,} rows, {len(df.columns)} columns")
        
        # Tampilkan informasi dataset
        print(f"\n   Dataset columns: {list(df.columns)}")
        print(f"   Data types:")
        for col in df.columns:
            print(f"     - {col}: {df[col].dtype}")
        
    except FileNotFoundError:
        print("❌ ERROR: File 'HealthLifestyleDataset.csv' tidak ditemukan!")
        print("   Pastikan file dataset ada di folder yang sama dengan script ini.")
        return
    
    # 2. SIMPLE PREPROCESSING
    print("\n⚙️  2. Preprocessing data...")
    
    # Buat copy untuk safety
    data = df.copy()
    
    # Drop kolom id jika ada
    if 'id' in data.columns:
        data = data.drop('id', axis=1)
        print("   ✅ Dropped 'id' column")
    
    # Konversi gender ke numeric
    if 'gender' in data.columns:
        # Coba berbagai format
        gender_mapping = {
            'Male': 1, 'male': 1, 'M': 1, '1': 1, 1: 1,
            'Female': 0, 'female': 0, 'F': 0, '0': 0, 0: 0
        }
        data['gender'] = data['gender'].astype(str).str.strip()
        data['gender'] = data['gender'].map(gender_mapping)
        
        # Isi NaN dengan 1 (male) sebagai default
        data['gender'] = data['gender'].fillna(1).astype(int)
        print("   ✅ Converted 'gender' to numeric")
    
    # Cek kolom target
    target_col = 'disease_risk'
    if target_col not in data.columns:
        print(f"   ⚠️  Target column '{target_col}' not found!")
        print("   Looking for alternative target columns...")
        
        # Coba cari kolom target lain
        possible_targets = ['risk', 'target', 'label', 'hasil', 'result']
        found = False
        
        for col in possible_targets:
            if col in data.columns:
                target_col = col
                print(f"   ✅ Found alternative target: '{target_col}'")
                found = True
                break
        
        if not found:
            # Buat target sederhana berdasarkan aturan
            print("   ⚠️  No target column found, creating synthetic target...")
            
            # Buat skor risiko sederhana
            risk_score = np.zeros(len(data))
            
            # Tambahkan berdasarkan beberapa kolom umum
            if 'bmi' in data.columns:
                risk_score += (data['bmi'] > 25).astype(int) * 2
            if 'smoker' in data.columns:
                risk_score += data['smoker'] * 3
            if 'alcohol' in data.columns:
                risk_score += data['alcohol'] * 2
            if 'family_history' in data.columns:
                risk_score += data['family_history'] * 2
            if 'cholesterol' in data.columns:
                risk_score += (data['cholesterol'] > 200).astype(int)
            
            data[target_col] = (risk_score > 5).astype(int)
            print(f"   ✅ Synthetic target created with distribution: {data[target_col].value_counts().to_dict()}")
    
    # 3. HANDLE MISSING VALUES
    print("\n🔧 3. Handling missing values...")
    
    # Untuk kolom numerik, isi dengan median
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if data[col].isnull().sum() > 0:
            median_val = data[col].median()
            data[col] = data[col].fillna(median_val)
            print(f"   ✅ Filled {col} with median: {median_val:.2f}")
    
    # 4. SELECT FEATURES & TARGET
    print("\n🎯 4. Preparing features and target...")
    
    # Pilih hanya kolom numerik untuk features
    X = data.select_dtypes(include=[np.number])
    
    # Pastikan target tidak ada di features
    if target_col in X.columns:
        X = X.drop(target_col, axis=1)
    
    y = data[target_col]
    
    print(f"   Features shape: {X.shape}")
    print(f"   Target distribution: {y.value_counts().to_dict()}")
    
    # 5. SPLIT DATA
    print("\n📊 5. Splitting data (80% train, 20% test)...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"   Training set: {X_train.shape}")
    print(f"   Testing set: {X_test.shape}")
    
    # 6. SCALING
    print("\n⚖️  6. Scaling features...")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 7. TRAINING OPTIONS
    print("\n" + "=" * 60)
    print("🤖 TRAINING OPTIONS:")
    print("1. VERY FAST (30 trees, < 15 detik)")
    print("2. FAST (50 trees, ~30 detik)")
    print("3. STANDARD (100 trees, ~1 menit)")
    print("4. ACCURATE (200 trees, 2-3 menit)")
    print("=" * 60)
    
    choice = input("\nPilih opsi (1/2/3/4): ").strip()
    
    # Parameter berdasarkan pilihan
    if choice == '1':
        n_trees = 30
        max_depth = 5
        print("\n⚡ Training VERY FAST model (30 trees)...")
    elif choice == '2':
        n_trees = 50
        max_depth = 10
        print("\n🚀 Training FAST model (50 trees)...")
    elif choice == '3':
        n_trees = 100
        max_depth = 15
        print("\n🎯 Training STANDARD model (100 trees)...")
    elif choice == '4':
        n_trees = 200
        max_depth = 20
        print("\n🏆 Training ACCURATE model (200 trees)...")
    else:
        print("❌ Pilihan tidak valid, menggunakan STANDARD (100 trees)")
        n_trees = 100
        max_depth = 15
    
    # 8. TRAIN MODEL
    print("   Training Random Forest...")
    start_time = time.time()
    
    model = RandomForestClassifier(
        n_estimators=n_trees,
        max_depth=max_depth,
        min_samples_split=10,
        min_samples_leaf=4,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1,  # Gunakan semua CPU cores
        class_weight='balanced'
    )
    
    model.fit(X_train_scaled, y_train)
    training_time = time.time() - start_time
    
    print(f"   ✅ Training completed in {training_time:.1f} seconds")
    
    # 9. EVALUATE
    print("\n📈 8. Evaluating model...")
    
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"   Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Low Risk', 'High Risk']))
    
    # 10. SAVE MODEL
    print("\n💾 9. Saving model and artifacts...")
    
    # Buat folder models jika belum ada
    os.makedirs('models', exist_ok=True)
    
    # Save model
    with open('models/model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("   ✅ Model saved: models/model.pkl")
    
    # Save scaler
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("   ✅ Scaler saved: models/scaler.pkl")
    
    # Save feature names
    with open('models/feature_names.pkl', 'wb') as f:
        pickle.dump(X.columns.tolist(), f)
    print("   ✅ Feature names saved: models/feature_names.pkl")
    
    # Save metadata
    metadata = {
        'accuracy': accuracy,
        'training_time': training_time,
        'n_trees': n_trees,
        'n_features': X.shape[1],
        'n_samples': len(X),
        'feature_names': X.columns.tolist(),
        'target_distribution': y.value_counts().to_dict(),
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open('models/metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)
    print("   ✅ Metadata saved: models/metadata.pkl")
    
    # 11. SUMMARY
    print("\n" + "=" * 70)
    print(f"🎉 TRAINING COMPLETED SUCCESSFULLY!")
    print(f"   ⏱️  Total time: {training_time:.1f} seconds")
    print(f"   📊 Accuracy: {accuracy*100:.2f}%")
    print(f"   🌳 Random Forest with {n_trees} trees")
    print(f"   💾 Model saved to 'models/' folder")
    print("\n   🚀 NEXT STEP:")
    print("      streamlit run app.py")
    print("=" * 70)
    
    # Quick test predictions
    print("\n🔮 QUICK TEST (5 random samples):")
    sample_indices = np.random.choice(len(X_test_scaled), 5, replace=False)
    
    for i, idx in enumerate(sample_indices):
        sample = X_test_scaled[idx].reshape(1, -1)
        prediction = model.predict(sample)[0]
        probability = model.predict_proba(sample)[0]
        actual = y_test.iloc[idx] if hasattr(y_test, 'iloc') else y_test[idx]
        
        status = "✓" if prediction == actual else "✗"
        print(f"   Sample {i+1}: {status} Predicted={prediction} ({probability[1]:.2f}), Actual={actual}")

if __name__ == "__main__":
    main()