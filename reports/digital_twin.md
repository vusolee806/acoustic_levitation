# Digital twin ngoại tuyến cho một hạt

Tính năng độc lập tại [DigitalTwin](../HemisAcoustic/digital_twin.py) và [CLI](../scripts/digital_twin.py). Mục tiêu là phát lại theo đồng hồ lệnh, so vị trí mô phỏng với camera và ước lượng một hệ số biên độ từ cân bằng tĩnh. Baseline b746fb1. Không thay đổi solver, XML, policy, replay hoặc checkpoint. Giữ nguyên các chỉnh sửa có sẵn trong .gitignore, cấu hình và script train SAC. README và PROJECT_CONTEXT bổ sung đường dẫn sử dụng.

## Chạy lại từ thư mục gốc

Python 3.11.15, MuJoCo 3.9.0, NumPy 2.2.6, Torch 2.5.1+cu121 chạy CPU, SciPy 1.13.1, Matplotlib 3.10.9. Dùng môi trường myenv trên máy này. Không lấy mẫu ngẫu nhiên hay tải checkpoint.

~~~powershell
$py = 'D:/python/envs/myenv/python.exe'
$env:OMP_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
$env:PYTHONUTF8='1'
& $py scripts/verify_piston_and_field.py
& $py -m unittest discover -s tests -p test_digital_twin.py -v
& $py -m scripts.digital_twin --demo --out reports/twin_demo
& $py -m scripts.digital_twin --demo --drag 0.000015 --out reports/twin_parity
git diff --check
~~~

## Kết quả kiểm tra

Mỗi demo chạy từ (0, 0, 0) tới (3, 2, 0) mm. Dùng generate_straight_line_trajectory với tốc độ đặt 30 mm/s, giữ đầu 150 ms, 25 mẫu di chuyển và giữ cuối 250 ms. Vận tốc ban đầu 0, hạt bắt đầu tại lệnh đầu nên có dao động do chưa ở cân bằng. Mỗi lệnh 5 ms tương ứng 50 bước XML. 105 lệnh, 5.250 bước, 525 ms. Tính sai số hạt trừ bẫy, RMS chuẩn 3D theo thời gian, khoảng cách đích tại thời điểm cuối. Ngưỡng 1 mm lấy từ target_radius của SAC, chỉ xét lúc cuối. Mất bẫy mô phỏng nếu thấp hơn bẫy trên 12 mm hoặc lệch 3D trên 15 mm theo run_case.

| Cấu hình | Đỉnh (mm) | RMS (mm) | Cuối (mm) | Không mất bẫy | Cuối ≤ 1 mm |
|---|---:|---:|---:|---|---|
| [Mặc định, lực cản XML](twin_demo/summary.json) | 1,97655 | 1,15816 | 1,00420 | Passed | Failed |
| [Thêm 1,5 × 10⁻⁵ N·s/m như verifier](twin_parity/summary.json) | 1,80506 | 1,00635 | 0,96822 | Passed | Passed |

- Mặc định có dao động Z rõ trong [sai số và quỹ đạo](twin_demo/tracking.png). Xem [lực](twin_demo/forces.png) và [thế Gor’kov](twin_demo/potential.png).
- Cùng lực cản với verifier cho [sai số và quỹ đạo](twin_parity/tracking.png), [lực](twin_parity/forces.png) và [thế Gor’kov](twin_parity/potential.png). Kết quả cuối phụ thuộc pha dao động. Chưa có cơ sở chọn lực cản này cho thiết bị.
- trace.csv ghi mọi bước trước tích phân, không giảm mẫu. Dòng cuối chỉ có vị trí. Lực áp ngoài bằng âm cộng cản bổ sung, MuJoCo tự tính lực thụ động và trọng lực. Các mặt cắt qua bẫy tại 0, 215, 525 ms dùng cùng pha với mô phỏng và chung thang nJ.

### Bằng chứng số

[6 kiểm thử](../tests/test_digital_twin.py) đều Passed.

| Kiểm tra | Tiêu chí và quan sát | Kết luận |
|---|---|---|
| So với run_case gốc | So tọa độ cuối từng chu kỳ 5 ms khi khớp lực cản. Sai khác lớn nhất 1,05 × 10⁻¹² mm dưới 10⁻⁸ mm cho sai số tích lũy float64 | Passed |
| Thời gian | Lệnh thứ hai tại 155 µs. Mẫu đúng 0, 100, 155, 255, 300 µs. Khôi phục bước gốc sau replay | Passed |
| Camera | Nội suy mô phỏng tại 50 µs, camera trừ mô phỏng (1, −2, 2) mm, RMSE 3D 3 mm. Bỏ 2 frame ngoài khoảng và 1 frame lỗi, giữ cờ rơi. Từ chối sai run_id và đảo thời gian | Passed |
| Kênh | Sắp ngược site, gain 0,5 tại +90° cho 0,5i trong 10⁻¹⁵. Từ chối thiếu site | Passed |
| Hình học và piston | 79 site XML, trục +Z cục bộ. Alignment min/mean 1,0000. Sai lệch cực đại so công thức Bessel 2,89 × 10⁻⁸, phía sau bằng 0 | Passed |
| Lực giữ pha cố định | Điểm (0,4, 0,3, −0,7) mm. Lực (−112,327, −18,821, 5,973) µN so với sai phân bước λ/512 (−112,692, −18,856, 5,974) µN. Lệch dưới 2% cho sai phân bậc hai. Chênh giữa hai lần tinh chỉnh giảm hơn 3 lần khi giảm nửa bước | Passed |
| Cân bằng tại bẫy gốc | Hạt tại (−0,01422, ≈0, −0,99094) mm. Lực dư 5,48 × 10⁻¹⁷ N dưới 10⁻¹² N. Trị riêng độ cứng đối xứng 0,01608, 0,07031, 0,28442 N/m đều dương với bước 1 µm | Passed |
| Khớp tĩnh giả lập | Từ p0 = 3 khôi phục 4,800000 Pa·m trong 10⁻⁶ bằng vị trí cân bằng tổng hợp | Passed |
| Phần cứng | realData có 42 PNG. Cần log gốc, đồng bộ, phép đổi tọa độ và lượt kiểm định độc lập để đo sai số thật | Unverified |

Dùng p0 = 4,8 Pa·m, biên độ áp suất phức đỉnh, 40 kHz, c₀ = 343 m/s, ρ₀ = 1,225 kg/m³. Twin trap cộng π phía x nhỏ hơn x bẫy. Hạt r = 1,8 mm, ρ = 40 kg/m³, cₚ = 1150 m/s, khối lượng 0,977 mg, trọng lượng 9,59 µN. λ = 8,575 mm, kr ≈ 1,32. Kiểm tra số dùng chung mô hình Gor’kov nên chưa xác lập độ chính xác vật lý cho kích thước hạt này.

## Dùng log thực

Gửi [gói biểu mẫu](hardware_twin.zip) theo [phiếu yêu cầu](../hardware_twin/README.md). Các CSV được Git bỏ qua, ZIP chứa cả bảy mẫu trống. Lưu log thực trong realData. Ví dụ sau giả định dữ liệu đã được chuẩn hóa và có các tệp tương ứng.

~~~powershell
& $py -m scripts.digital_twin --fit-static realData/static.csv --out logs/fit
$p0 = (Get-Content logs/fit/fit.json -Raw | ConvertFrom-Json).p0_pa_m
& $py -m scripts.digital_twin --commands realData/check/commands.csv --camera realData/check/camera.csv --p0 $p0 --out logs/check
~~~

- static.csv gồm từng điểm đã ổn định, cùng mẫu hạt và cấu hình phát. fit_static tối thiểu hóa tổng bình phương chuẩn của s F_âm + mg với s dương, trả p0 nhân căn s. Kiểm tra force_rms_uN so với trọng lượng và chất lượng dữ liệu trước khi dùng. Không tự cập nhật mặc định. Nếu đã chuẩn hóa đáp ứng, thêm cùng tùy chọn `--channels realData/channels.csv` khi fit và replay.
- Chỉ dùng trap_xyz để tái tạo pha twin trap, nhân gain × exp(i phase_deg π/180) theo site 1–79. Chưa giải mã phases.csv, duty thay đổi hay firmware. mapping, phases và runs lưu phục vụ chuyển đổi sau khi có quy ước thực. Không nối trực tiếp FPGA, không tự điều khiển hay huấn luyện.
- Một run_id cho mỗi cặp log, cùng đồng hồ µs. Từ t_apply_us đầu đến t_capture_us cuối hoặc chỉ định `--duration-us` lớn hơn thời điểm tương đối của lệnh cuối. Có thể bỏ camera khi chỉ định thời lượng. Giữ lệnh đến lần áp kế tiếp, rút ngắn bước tại biên. Vị trí đầu mặc định bằng bẫy đầu, dùng `--initial-mm X Y Z` theo vị trí đo tại mốc đầu nếu có. Giả định bắt đầu đứng yên.
- Chọn thư mục đầu ra riêng từng lượt. summary.json tách lỗi bám bẫy và RMSE camera. camera_minus_sim.csv dùng tọa độ camera trừ mô phỏng nội suy tại t_capture_us hợp lệ. RMSE tính theo frame trong cửa sổ, bao gồm cả frame hợp lệ sau rơi. Xem drop_frames_us riêng. Không dùng lượt fit để công bố sai số.
