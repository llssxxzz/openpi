import csv
import re
import matplotlib.pyplot as plt

def read_baseline(csv_path):
    x, y = [], []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            x.append(float(row['psnr_db']))
            y.append(float(row['success_rate']) * 100)
    return x, y

def read_jscc(md_path):
    x, y = [], []
    with open(md_path, 'r') as f:
        lines = f.readlines()
        for line in lines:
            if '|' in line and 'JSCC SNR (dB)' not in line and '---' not in line:
                parts = [p.strip() for p in line.split('|')]
                if len(parts) >= 5:
                    try:
                        jscc_snr = float(parts[3])
                        success_rate = float(parts[4])
                        x.append(jscc_snr)
                        y.append(success_rate)
                    except ValueError:
                        continue
    return x, y

baseline_csv = '/home/hzy/openpi/data/libero/psnr_reports/libero_spatial_noise_sweep.csv'
jscc_md = '/home/hzy/openpi/data/libero/swin-jscc-reports/libero_spatial_noise_sweep.md'
output_img = '/home/hzy/openpi/data/libero/swin-jscc-reports/libero_spatial_swin_jscc_vs_no_jscc_line.png'
output_csv = '/home/hzy/openpi/data/libero/swin-jscc-reports/libero_spatial_swin_jscc_vs_no_jscc_points.csv'

bx, by = read_baseline(baseline_csv)
jx, jy = read_jscc(jscc_md)

plt.figure(figsize=(10, 6))
plt.plot(bx, by, marker='o', label='No Swin-JSCC (Image SNR sweep)')
plt.plot(jx, jy, marker='s', label='With Swin-JSCC (JSCC SNR sweep)')
plt.xlabel('SNR (dB)')
plt.ylabel('Success Rate (%)')
plt.title('Success Rate vs Noise Level')
plt.legend()
plt.grid(True)
plt.savefig(output_img)

with open(output_csv, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['series', 'db', 'success_rate_percent'])
    for x_val, y_val in zip(bx, by):
        writer.writerow(['No Swin-JSCC', x_val, y_val])
    for x_val, y_val in zip(jx, jy):
        writer.writerow(['With Swin-JSCC', x_val, y_val])

print(f"Image saved to: {output_img}")
print(f"CSV saved to: {output_csv}")
print(f"Baseline points: {len(bx)}")
print(f"JSCC points: {len(jx)}")
