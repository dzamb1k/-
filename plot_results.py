import pandas as pd, matplotlib.pyplot as plt, seaborn as sns, os
sns.set_theme(style="whitegrid")

def main():
    if not os.path.exists('results/experiments.csv'):
        print("❌ Сначала запустите run_experiments.py")
        return
        
    df = pd.read_csv('results/experiments.csv')
    os.makedirs('figures', exist_ok=True)
    
    # 1. Error vs Depth
    d_df = df[df['task']=='depth']
    plt.figure(figsize=(6,4))
    plt.errorbar(d_df['depth'], d_df['loss'], yerr=d_df['std'], fmt='o-', capsize=4)
    plt.xlabel('Глубина сети (J)')
    plt.ylabel('L2 ошибка (тест)')
    plt.title('Зависимость ошибки аппроксимации от глубины')
    plt.savefig('figures/error_vs_depth.pdf', bbox_inches='tight')
    
    # 2. Абляции
    a_df = df[df['task']=='ablation']
    plt.figure(figsize=(8,4))
    sns.barplot(data=a_df, x='config', y='loss', palette='viridis', capsize=0.05, errorbar='sd')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('L2 ошибка')
    plt.title('Абляционные исследования (среднее ± станд. откл.)')
    plt.tight_layout()
    plt.savefig('figures/ablations.pdf', bbox_inches='tight')
    
    print("📊 Графики сохранены в figures/")

if __name__ == '__main__':
    main()