import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor

# 1. Veriyi oku
df = pd.read_csv("G01_Iris_Cicekleri.csv")
print("Satır, Sütun:", df.shape)
print("Eksik değer var mı?:", df.isna().sum().to_dict())

# 2. Girdi (X) ve tahmin edilecek hedef (y) ayır
X = df.drop(columns=["species"])
y = df["species"]

# 3. %80 eğitim, %20 test olarak böl
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Sayı ölçeklerini eşitle (sadece train'e fit, test'e transform)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 5. 3 farklı model dene
modeller = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVC": SVC(random_state=42),
}

for ad, model in modeller.items():
    model.fit(X_train_s, y_train)          # Öğren
    tahmin = model.predict(X_test_s)       # Tahmin et
    acc = accuracy_score(y_test, tahmin)
    f1 = f1_score(y_test, tahmin, average="macro")
    print(f"{ad:20s} -> Accuracy: {acc:.4f} | Macro-F1: {f1:.4f}")
    
print("\n--- 2. VERİ KÜMESİ: ŞARAP ---")
df2 = pd.read_csv("G02_Kimyasal_Olcumler.csv")
print("Satır, Sütun:", df2.shape)
print("Eksik değer var mı?:", int(df2.isna().sum().sum()))

X2 = df2.drop(columns=["wine_class"])
y2 = df2["wine_class"]

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.2, random_state=42, stratify=y2
)

scaler2 = StandardScaler()
X2_train_s = scaler2.fit_transform(X2_train)
X2_test_s = scaler2.transform(X2_test)

modeller2 = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVC": SVC(random_state=42),
}

for ad, model in modeller2.items():
    model.fit(X2_train_s, y2_train)
    tahmin2 = model.predict(X2_test_s)
    acc2 = accuracy_score(y2_test, tahmin2)
    f1_2 = f1_score(y2_test, tahmin2, average="macro")
    print(f"{ad:20s} -> Accuracy: {acc2:.4f} | Macro-F1: {f1_2:.4f}")

print("\n--- 3. VERİ KÜMESİ: DİYABET ---")
df3 = pd.read_csv("G03_Diyabet_Ilerleme_Verisi.csv")
print("Satır, Sütun:", df3.shape)
print("Eksik değer var mı?:", int(df3.isna().sum().sum()))

X3 = df3.drop(columns=["progression_score"])
y3 = df3["progression_score"]

X3_train, X3_test, y3_train, y3_test = train_test_split(
    X3, y3, test_size=0.2, random_state=42
)

scaler3 = StandardScaler()
X3_train_s = scaler3.fit_transform(X3_train)
X3_test_s = scaler3.transform(X3_test)

modeller3 = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "RandomForestRegressor": RandomForestRegressor(n_estimators=100, random_state=42),
}

for ad, model in modeller3.items():
    model.fit(X3_train_s, y3_train)
    tahmin3 = model.predict(X3_test_s)
    mae3 = mean_absolute_error(y3_test, tahmin3)
    r2_3 = r2_score(y3_test, tahmin3)
    print(f"{ad:22s} -> MAE: {mae3:.4f} | R2: {r2_3:.4f}")