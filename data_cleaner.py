import pandas as pd
import numpy as np
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class UsedCarDataCleaner:
    def __init__(self, raw_data_path):
        self.raw_data_path = raw_data_path
        self.df = None

    def load_data(self):
        logging.info(f"正在加载原始数据: {self.raw_data_path}")
        self.df = pd.read_csv(self.raw_data_path)
        return self

    def remove_duplicates(self):
        """规则1：基于多字段匹配（品牌+车型+里程+上牌时间）进行去重"""
        before_count = len(self.df)
        subset_cols = ['brand', 'model', 'mileage', 'production_year']
        self.df.drop_duplicates(subset=subset_cols, keep='last', inplace=True)
        logging.info(f"去重完成: 删除了 {before_count - len(self.df)} 条重复数据")
        return self

    def handle_missing_values(self):
        """规则2：缺失值处理 (中位数填充 + 标志位)"""
        # 针对里程和价格使用中位数填充，并增加标志位
        for col in ['mileage', 'final_price']:
            if self.df[col].isnull().sum() > 0:
                # 增加标志位特征，记录该行是否是填充的数据
                self.df[f'{col}_is_imputed'] = self.df[col].isnull().astype(int)
                median_val = self.df[col].median()
                self.df[col].fillna(median_val, inplace=True)
        logging.info("缺失值处理完成：已应用中位数填充并添加标志位")
        return self

    def handle_outliers_3sigma(self):
        """规则3：异常值处理 (3σ原则 + 业务规则)"""
        before_count = len(self.df)

        # 业务规则：价格必须大于0且小于常见豪车极值（例如1000万）
        self.df = self.df[(self.df['final_price'] > 0) & (self.df['final_price'] < 1000)]

        # 3σ原则处理里程异常值
        mean_mileage = self.df['mileage'].mean()
        std_mileage = self.df['mileage'].std()
        lower_bound = mean_mileage - 3 * std_mileage
        upper_bound = mean_mileage + 3 * std_mileage

        # 剔除极端里程数据
        self.df = self.df[(self.df['mileage'] >= max(0, lower_bound)) & (self.df['mileage'] <= upper_bound)]

        logging.info(f"异常值处理完成: 根据业务和3σ原则过滤了 {before_count - len(self.df)} 条脏数据")
        return self

    def standardize_formats(self):
        """规则4：格式标准化 (统一映射表)"""
        # 变速箱类型统一
        transmission_map = {
            '手自一体': '自动',
            'AT': '自动',
            'MT': '手动',
            '双离合': '自动',
            'CVT无级变速': '自动'
        }
        self.df['transmission'] = self.df['transmission'].replace(transmission_map)
        logging.info("格式标准化完成：变速箱等字段已映射统一")
        return self

    def execute_pipeline(self, output_path):
        """执行完整清洗流水线并导出"""
        logging.info("--- 开始执行数据清洗 Pipeline ---")
        self.load_data()\
            .remove_duplicates()\
            .handle_missing_values()\
            .handle_outliers_3sigma()\
            .standardize_formats()

        # 导出清洗后的数据
        self.df.to_csv(output_path, index=False)
        logging.info(f"--- 清洗完毕，数据已导出至: {output_path} ---")

# ================= 使用示例 =================
if __name__ == "__main__":
    # 模拟执行数据流转
    cleaner = UsedCarDataCleaner(raw_data_path="raw_vehicles_data.csv")
    cleaner.execute_pipeline(output_path="vehicles_cleaned.csv")