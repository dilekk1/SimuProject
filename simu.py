import os
import random
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations

# Tedavi Etki Düzeyleri
TREATMENT_EFFECTS = {
    'neural': 0.57,
    'prolo': 0.7,
    'ozone': 0.25,
    'exercise': 0.45  # bu, >30 gün egzersiz yapanlar için
}

TREATMENTS = ['neural', 'prolo', 'ozone', 'exercise']
DAYS = 90
NUM_PATIENTS = 200
RESULTS_DIR = "simulation_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Hasta sınıfı
class Patient:
    def __init__(self, id, age, weight, herniation_level, treatment_combo, exercise_days):
        self.id = id
        self.age = age
        self.weight = weight
        self.herniation_level = herniation_level
        self.treatment_combo = treatment_combo
        self.exercise_days = exercise_days
        self.recovery_score = 0
        self.daily_scores = []

    def act(self, day):
        score = 0
        for treatment in self.treatment_combo:
            if treatment == 'exercise':
                if day < self.exercise_days:
                    if self.exercise_days < 30:
                        score += 0.1  # düşük etki
                    else:
                        score += TREATMENT_EFFECTS[treatment]
            else:
                score += TREATMENT_EFFECTS[treatment]
        score /= self.herniation_level
        score -= (self.weight - 70) * 0.01
        score -= (self.age - 30) * 0.02
        score = max(score, 0)
        self.recovery_score += score
        self.daily_scores.append(self.recovery_score)

# Kombinasyon üretimi
def generate_combinations():
    combos = []
    for i in range(1, len(TREATMENTS)+1):
        combos.extend(list(combinations(TREATMENTS, i)))
    return combos

def analyze_simulation_results(df_patients):
    # Genel ayar
    sns.set(style="whitegrid")
    
    # Egzersiz yapan/yapmayan gruplar
    has_ex = df_patients[df_patients["Combo"].str.contains("exercise")]
    no_ex = df_patients[~df_patients["Combo"].str.contains("exercise")]

    avg_has = has_ex["Score"].mean()
    avg_no = no_ex["Score"].mean()

    print("\n--- Egzersiz Etkisi Analizi ---")
    print(f"Egzersiz yapan hasta sayısı: {len(has_ex)}")
    print(f"Egzersiz yapmayan hasta sayısı: {len(no_ex)}")
    print(f"Ortalama skor (Egzersiz yapan): {avg_has:.2f}")
    print(f"Ortalama skor (Egzersiz yapmayan): {avg_no:.2f}")
    if avg_has > avg_no:
        print("📈 Egzersiz yapan hastalarda genel olarak daha yüksek iyileşme puanı gözlemlendi.")
    else:
        print("📉 Egzersiz yapanların ortalama skoru beklenenden düşük. Yaş/kilo/fıtık düzeyi etkili olabilir.")

    # Düşük skorlu egzersizli hastalar
    low_ex = has_ex[has_ex["Score"] < avg_has - 10]
    if not low_ex.empty:
        print("\n🔍 Düşük skorlu egzersizli hastalar:")
        print(low_ex[['ID', 'Age', 'Weight', 'Herniation', 'Score']])

    # En iyi 5 kombinasyon ve istatistikleri
    combo_stats = {}
    for _, row in df_patients.iterrows():
        key = row['Combo']
        combo_stats.setdefault(key, []).append(row['Score'])
    combo_avg = {k: sum(v)/len(v) for k, v in combo_stats.items()}
    combo_counts = {k: len(v) for k,v in combo_stats.items()}
    combo_df = pd.DataFrame({
        'Combination': list(combo_avg.keys()),
        'Avg Score': list(combo_avg.values()),
        'Num Patients': list(combo_counts.values())
    }).sort_values(by='Avg Score', ascending=False)

    print("\nTop 5 Treatment Combinations:")
    print(f"{'Combination':<40} {'Avg Score':>10} {'# Patients':>12}")
    print("-" * 70)
    for _, row in combo_df.head(5).iterrows():
        print(f"{row['Combination']:<40} {row['Avg Score']:>10.2f} {int(row['Num Patients']):>12}")

    # En iyi combo
    best_combo = combo_df.iloc[0]['Combination']
    best_combo_patients = df_patients[df_patients['Combo'] == best_combo]

    print(f"\n✅ Best Combo: {best_combo} with Avg Score: {combo_df.iloc[0]['Avg Score']:.2f} ({int(combo_df.iloc[0]['Num Patients'])} patients)")

    # Grafik: En iyi kombinasyondaki hastaların Yaş, Kilo, Fıtık dağılımı
    plt.figure(figsize=(10,6))
    sns.scatterplot(data=best_combo_patients, x='Age', y='Score', size='Weight', hue='Herniation',
                    palette='viridis', sizes=(20, 200), alpha=0.8, edgecolor='k')
    plt.title(f"Best Combo '{best_combo}' Patients: Score by Age and Weight (Color = Herniation)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/best_combo_age_weight_herniation.png")
    plt.close()

    # Egzersiz yapmayan ama yüksek skor alanlar (ör: üst çeyrek)
    no_ex_high = no_ex[no_ex['Score'] >= no_ex['Score'].quantile(0.75)]
    if not no_ex_high.empty:
        print(f"\n🎯 Egzersiz yapmayan ancak yüksek skor alan (üst %25) {len(no_ex_high)} hasta:")
        print(no_ex_high[['ID', 'Age', 'Weight', 'Herniation', 'Score']])

        # Grafik: Egzersiz yapmayan iyi skor alanlar Yaş ve Kilo
        plt.figure(figsize=(10,6))
        sns.scatterplot(data=no_ex_high, x='Age', y='Score', size='Weight', hue='Herniation',
                        palette='coolwarm', sizes=(20, 200), alpha=0.8, edgecolor='k')
        plt.title("High Scoring Non-Exercise Patients: Score by Age and Weight")
        plt.tight_layout()
        plt.savefig(f"{RESULTS_DIR}/no_ex_high_score_age_weight.png")
        plt.close()

    # Egzersizli-egzersizsiz skor karşılaştırması boxplot
    plt.figure(figsize=(8,5))
    sns.boxplot(data=df_patients.assign(Exercise=df_patients["Combo"].str.contains("exercise")),
                x="Exercise", y="Score", palette=["#7fc97f", "#beaed4"])
    plt.title("Score Distribution: Exercise vs No Exercise")
    plt.xlabel("Exercise Applied")
    plt.ylabel("Recovery Score")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/exercise_vs_no_exercise_boxplot.png")
    plt.close()

    print(f"\n📁 Tüm analiz grafikleri '{RESULTS_DIR}' klasörüne kaydedildi.")

# Hasta üretimi
treatment_combos = generate_combinations()
patients = []
for i in range(NUM_PATIENTS):
    age = random.randint(20, 70)
    weight = random.randint(50, 100)
    herniation = random.randint(1, 5)
    combo = random.choice(treatment_combos)
    exercise_days = random.randint(0, DAYS) if 'exercise' in combo else 0
    patient = Patient(i+1, age, weight, herniation, combo, exercise_days)
    patients.append(patient)

# Simülasyon başlat
print("Starting simulation for 3 months...\n")
for day in range(1, DAYS+1):
    for patient in patients:
        patient.act(day)
    if day % 10 == 1 or day == DAYS:
        print(f"Day {day}/{DAYS} completed...")

print("\nSimulation completed.\n")

# DataFrame oluştur
df_patients = pd.DataFrame([{
    'ID': p.id,
    'Age': p.age,
    'Weight': p.weight,
    'Herniation': p.herniation_level,
    'Combo': '+'.join(sorted([
        t if t != 'exercise' else 
        ('exercise(<30)' if p.exercise_days < 30 else 'exercise(≥30)')
        for t in p.treatment_combo
    ])),
    'Score': round(p.recovery_score, 2)
} for p in patients])

# Simülasyon sonuç grafikleri (isteğe bağlı, orijinal koddan)
plt.figure(figsize=(12, 6))
for p in patients:
    plt.plot(p.daily_scores, alpha=0.3)
plt.title("Patient Recovery Curves Over 90 Days")
plt.xlabel("Day")
plt.ylabel("Cumulative Recovery Score")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/results_patient_curves.png")
plt.close()

# Ortalama skor grafiği
avg_scores = [sum(day)/NUM_PATIENTS for day in zip(*[p.daily_scores for p in patients])]
plt.figure(figsize=(10, 5))
plt.plot(avg_scores, color='black', linewidth=2)
plt.title("Average Recovery Score Over Time")
plt.xlabel("Day")
plt.ylabel("Average Score")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/results_avg_curve.png")
plt.close()

# Kombinasyon bazlı histogram
combo_stats = {}
for p in patients:
    treatments_str = '+'.join(sorted(p.treatment_combo))
    combo_stats.setdefault(treatments_str, []).append(p.recovery_score)
combo_avg = {k: sum(v)/len(v) for k, v in combo_stats.items()}
combo_df = pd.DataFrame({
    'Combination': list(combo_avg.keys()),
    'Avg Score': list(combo_avg.values())
}).sort_values(by='Avg Score', ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(data=combo_df, x="Avg Score", y="Combination", palette="viridis")
plt.title("Average Recovery Score by Treatment Combination")
plt.xlabel("Average Score")
plt.ylabel("Combination")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/combo_avg_score.png")
plt.close()

# Otomatik analiz fonksiyonunu çağır (otomatik raporlama)
analyze_simulation_results(df_patients)
