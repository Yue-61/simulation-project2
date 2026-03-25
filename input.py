import pandas as pd
import numpy as np
import scipy.stats as st
import warnings
import re

# Suppress optimization warnings during MLE fitting
warnings.filterwarnings("ignore")

def analyze_arrival_process(data: pd.Series) -> None:
    """
    Estimate the rate parameter (lambda) for the exponential arrival process.
    Perform Kolmogorov-Smirnov (K-S) goodness-of-fit test to validate.
    """
    # Calculate Mean Interarrival Time and Rate (Lambda)
    mean_ia = data.mean()
    lambda_rate = 1.0 / mean_ia
    
    # Perform K-S test against theoretical exponential distribution
    # loc=0 ensures the distribution starts at 0; scale represents the mean
    d_stat, p_value = st.kstest(data, 'expon', args=(0, mean_ia))
    
    print("="*50)
    print("1. ARRIVAL PROCESS")
    print("="*50)
    print("Assumed Distribution : Exponential")
    print(f"Sample Mean          : {mean_ia:.4f} minutes")
    print(f"Estimated Rate (λ)   : {lambda_rate:.4f} orders/minute")
    print(f"K-S Statistic        : {d_stat:.4f}")
    print(f"P-value              : {p_value:.4f}\n")


def fit_and_evaluate_process(data: pd.Series, process_name: str) -> None:
    """
    Fit candidate continuous distributions via Maximum Likelihood Estimation (MLE).
    Evaluate goodness-of-fit using the Kolmogorov-Smirnov test and select the optimum.
    """
    # Define candidate distributions common in simulation modeling
    candidates = {
        'Normal': st.norm,
        'Lognormal': st.lognorm,
        'Exponential': st.expon,
        'Uniform': st.uniform,
        'Triangular': st.triang,
        'Gamma': st.gamma,
        'Weibull': st.weibull_min
    }
    
    best_dist = None
    best_p_val = -1.0
    best_params = ()
    best_stat = float('inf')
    
    for name, dist in candidates.items():
        # Estimate parameters using MLE
        params = dist.fit(data)
        
        # Perform K-S goodness-of-fit test
        d_stat, p_value = st.kstest(data, dist.name, args=params)
        
        # Identify the distribution with the highest p-value
        if p_value > best_p_val:
            best_p_val = p_value
            best_dist = name
            best_params = params
            best_stat = d_stat
            
    print("-" * 50)
    print(f"PROCESS: {process_name}")
    print("-" * 50)
    print(f"Best Fitting Distribution : {best_dist}")
    print(f"MLE Parameters            : {best_params}")
    print(f"K-S Test Statistic        : {best_stat:.4f}")
    print(f"P-value                   : {best_p_val:.4f}")
    
    # Scientific conclusion based on alpha = 0.05
    if best_p_val >= 0.05:
        print("Conclusion: Fail to reject the null hypothesis (α=0.05).")
        print("            The statistical fit is adequately supported.")
    else:
        print("Conclusion: Reject the null hypothesis (α=0.05).")
        print("            Consider an empirical distribution if necessary.")
    print("\n")

def main():
    file_path = 'Data_File.xls'
    processed_series = []

    try:
        # 1. 逐行读取文件
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
            for i, line in enumerate(lines):
                # 2. 使用正则表达式提取行中所有的数字（包含小数点）
                # 这个模式会匹配如 2.39147 或 5 这样的数字，自动跳过前面的文字
                numbers = re.findall(r"[-+]?\d*\.\d+|\d+", line)
                
                if not numbers:
                    print(f"第 {i+1} 行未检测到数字，已跳过。")
                    continue
                
                # 3. 将提取到的字符串数字转换为浮点数列表，再转为 Pandas Series
                data_series = pd.Series([float(n) for n in numbers])
                processed_series.append(data_series)

        # 4. 确保我们抓到了足够的行数据（对应你代码里的 4 个过程）
        if len(processed_series) < 4:
            print(f"错误：文件中共检测到 {len(processed_series)} 组数据，但程序需要 4 组。")
            return

        # 5. 将处理好的数据分发给各个变量
        arrival_data        = processed_series[0]
        initial_phase_data  = processed_series[1]
        keyboard_mouse_data = processed_series[2]
        case_assembly_data  = processed_series[3]

        # --- 以下是调用你原来的分析函数 ---
        # 1. Analyze Order Arrivals
        analyze_arrival_process(arrival_data)

        # 2. Analyze Manufacturing Processes
        print("="*50)
        print("2. MANUFACTURING PROCESSES (DISTRIBUTION FITTING)")
        print("="*50)
        fit_and_evaluate_process(initial_phase_data, "Initial Phase Processing")
        fit_and_evaluate_process(keyboard_mouse_data, "Placing Keyboard and Mouse")
        fit_and_evaluate_process(case_assembly_data, "Assembling the Case")

    except FileNotFoundError:
        print(f"错误：没找到文件 '{file_path}'")
    except Exception as e:
        print(f"处理文件时发生意外错误: {e}")

if __name__ == "__main__":
    main()