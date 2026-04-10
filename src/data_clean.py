import os
import pandas as pd
import numpy as np

def clean_and_merge_data(vehicle_file, pricing_file, output_file):
    v_df = pd.read_csv(vehicle_file)
    p_df = pd.read_csv(pricing_file)
    p_df.columns = p_df.columns.str.strip()

    v_df['datetime'] = pd.to_datetime(v_df['datetime'])
    p_df['Date'] = pd.to_datetime(p_df['Date'], errors='coerce')

    time_col = [c for c in p_df.columns if 'Time' in c][0]
    
    p_df['Hour'] = pd.to_datetime(p_df[time_col], format='%I:%M %p', errors='coerce').dt.hour
    (v_df['Month'], v_df['Day'], v_df['Hour']) = (v_df['datetime'].dt.month, v_df['datetime'].dt.day, v_df['datetime'].dt.hour)
    (p_df['Month'], p_df['Day']) = (p_df['Date'].dt.month, p_df['Date'].dt.day)
    
    merged = pd.merge(v_df, p_df[['Month', 'Day', 'Hour', 'Price']], on=['Month', 'Day', 'Hour'], how='left')
    merged['Price'] = merged['Price'].ffill().bfill().fillna(3.5)
    
    conditions = [merged['Status1'] == 'Driving', (merged['Status1'] == 'Parked') & (merged['Home'] == 1), (merged['Status1'] == 'Parked') & (merged['Home'] == 0)]
    choices = ['Driving', 'Home', 'Public']
    
    merged['Location'] = np.select(conditions, choices, default='Unknown')
    merged['SOC_Delta'] = merged['SOC'].diff().fillna(0)
    merged['Energy_Required'] = np.where(merged['Location'] == 'Driving', -merged['SOC_Delta'], 0.0)
    merged['Energy_Required'] = merged['Energy_Required'].clip(lower=0)
    
    merged['Grid_Signal'] = 0
    final_df = merged[['datetime', 'Location', 'SOC', 'Energy_Required', 'Grid_Signal', 'Price']]
    split_idx = int(len(final_df) * 0.8)
    train_df = final_df.iloc[:split_idx]
    val_df = final_df.iloc[split_idx:]
    train_file = output_file.replace('.csv', '_train.csv')
    val_file = output_file.replace('.csv', '_val.csv')
    train_df.to_csv(train_file, index=False)
    val_df.to_csv(val_file, index=False)
    
    print(f'[+] Success: Created {train_file} ({len(train_df)} rows) and {val_file} ({len(val_df)} rows).')

if __name__ == '__main__':
    clean_and_merge_data(os.path.join(os.path.dirname(__file__), '../data/Audi_e-tron_01-01-2020_to_01-01-2020.csv'), 
                         os.path.join(os.path.dirname(__file__), '../data/HourlyFlexPricing_PGE_EV2AP_012041131.csv'), 
                         os.path.join(os.path.dirname(__file__), '../data/mdp_observation_matrix.csv'))