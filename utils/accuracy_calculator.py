import math
def calculate_binomial_probability(PA: float, m: int, n: int) -> float:
    """
    计算二项分布概率：在m次独立试验中，成功（抽出黑球）n次的概率

    参数:
        PA: 单次抽出黑球的概率 (0 ≤ PA ≤ 1)
        m: 总抽取次数 (正整数)
        n: 抽出黑球的次数 (0 ≤ n ≤ m)

    返回:
        概率值 (保留4位小数)
    """
    # 验证输入有效性
    if not (0 <= PA <= 1):
        raise ValueError("PA必须是0到1之间的概率值")
    if not isinstance(m, int) or m <= 0:
        raise ValueError("m必须是正整数")
    if not isinstance(n, int) or not (0 <= n <= m):
        raise ValueError("n必须是0到m之间的整数")

    # 计算组合数 C(m, n) = m!/(n!*(m-n)!)
    combination = math.comb(m, n)

    # 计算二项分布概率 P(n) = C(m,n) * PA^n * (1-PA)^(m-n)
    probability = combination * (PA ** n) * ((1 - PA) ** (m - n))

    return round(probability, 4)  # 结果保留4位小数

def calculate_accuracy(possibility, m=9):
    result = 0
    for i in range((int)((m+1)/2),m+1):
        result += calculate_binomial_probability(possibility, m, i)
    return result
    # return  (
    # calculate_binomial_probability(PA=possibility, m=m, n=4)+calculate_binomial_probability(PA=possibility, m=m, n=5)+
    # calculate_binomial_probability(PA=possibility, m=m, n=6)+calculate_binomial_probability(PA=possibility, m=m, n=7)
    #              )

m = 7
# print(calculate_binomial_probability(PA=possibility, m=7, n=4)+calculate_binomial_probability(PA=possibility, m=7, n=5)+
#       calculate_binomial_probability(PA=possibility, m=7, n=6)+calculate_binomial_probability(PA=possibility, m=7, n=7))

data = [0.8445,0.8533,0.8448,0.8667,0.8333,0.8754,0.8443,0.8835,0.8626,0.8956]
avg = 0
for i in range(len(data)):
    avg+=data[i]
print("平均：:"+str(avg/10))
accu_list = [calculate_accuracy(p, m) for p in data]
avg = 0
result = 1
print(accu_list)
for i in range(len(accu_list)):
    result *= accu_list[i]
    avg+=accu_list[i]
print("最终结果:"+str(result))
print("平均：:"+str(avg/10))