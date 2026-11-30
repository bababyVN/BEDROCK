# Giải Mã BEDROCK: Tại Sao Không Thể Dự Đoán Tương Lai Nhưng Vẫn Sống Sót & Sinh Lời Từ Biến Động?

> **Tác giả:** Le Quang Huy (`lequanghuy564738@gmail.com` · ORCID: [0009-0002-6936-0664](https://orcid.org/0009-0002-6936-0664))  
> **Repo chính thức:** [github.com/bababyVN/BEDROCK](https://github.com/bababyVN/BEDROCK)  
> **Bản PDF học thuật (LaTeX 2 cột):** [paper/BEDROCK_Paper.pdf](../paper/BEDROCK_Paper.pdf) · **Chứng minh Lean 4 (`0 sorry`):** [`proofs/BEDROCK.lean`](../proofs/BEDROCK.lean)

Tài liệu này được viết để **bạn đọc hiểu sâu bản chất toán học, trực giác vận hành và cả những điểm yếu chí tử của BEDROCK** — bằng ngôn ngữ đời thường nhưng **trung thực tuyệt đối với từng con số đo được**, không tô hồng hay thổi phồng như bài quảng cáo bot giao dịch.

---

## 1. Câu Hỏi Gốc Rễ: Thế Giới Đầu Tư Kẹt Ở Tam Giác Quỷ Nào?

Giả sử bạn có $\$10{,}000$ và không biết 10 năm tới Bitcoin, chứng khoán hay vàng sẽ đi lên, sập $-90\%$, hay lên đỉnh rồi tụt sạch về mo:

1. **Cách 1 — Ôm lì (`Buy & Hold`):** Nếu tài sản tăng đều như `NVDA` (`65.22x`) hay `SPY` (`3.85x`), ôm lì là vua. Nhưng trên thị trường nhiều sóng lớn như crypto/meme, nó từng sụt **`83%–96%`** tài khoản. Tệ hơn: nếu thị trường đi một vòng **"Núi" ($P \to 1/P$)** rồi quay về vạch xuất phát, ôm lì mất trắng 10 năm thời gian (`1.00x`).
2. **Cách 2 — Bơm hút biến động đều (`Shannon 50/50`):** Luôn giữ đúng `50%` tiền mặt và `50%` tài sản. Giá tăng thì chốt bớt, giá giảm thì múc thêm. Toán học chứng minh bạn thu về một dòng lợi nhuận đều đặn bằng $\frac{1}{8}\sigma^2$ (phương sai biến động) ngay cả khi giá về lại mo! Nhưng khi thị trường rơi vào **"Địa ngục một chiều" ($1/P$)** như nhiều đồng coin sập liên tục, việc cứ giảm lại mua thêm làm `Shannon 50/50` bị rút máu (`0.49x` trên BTC $1/P$ tại `0%` APY).
3. **Cách 3 — Đu sóng đòn bẩy (`SMA200 1.5x Lev`):** Cứ giá trên trung bình 200 ngày là mượn tiền đánh `1.5x`. Chỉ cần một cây nến giật râu bất ngờ trong ngày là sàn thanh lý trắng tay (`28/196` lần cháy trên bộ kiểm định 49 tài sản ở `0%` APY!).

**Ý tưởng cốt lõi của BEDROCK là không đoán xem ngày mai tăng hay giảm.** Thay vào đó, nó giải bài toán kỹ thuật:  
> *"Khi sóng rõ và êm thì giữ tài sản để ăn xu hướng (`Trend`); khi thị trường nhiễu nhưng không sập thì bật chế độ bơm hút biến động (`Shannon`); khi xuất hiện dấu hiệu gãy cấu trúc hay nhảy giá bất thường thì thu nhỏ về tiền mặt (`Spot-Safe`) và khóa mọi kèo đòn bẩy nếu không có lớp đệm lãi thực (`Cushion`)."*

---

## 2. Giải Phẫu 6 Tầng Não Của BEDROCK (Mỗi Tầng Làm Đúng Một Việc)

Mọi phép tính của BEDROCK trên nến $t$ chỉ được phép nhìn dữ liệu đã đóng cửa từ ngày $t-1$ trở về trước ($\mathcal{F}_{t-1}$) và chỉ khớp lệnh tại giá mở cửa nến $t$:

### Tầng 1 — Tách "Sóng Thật" Khỏi "Cú Giật Râu" (`Bipower Variation` & `Kalman`)
- Rất nhiều bot nhìn nhầm một cú tin tức giật râu $15\%$ trong 1 ngày là "biến động dài hạn tăng". BEDROCK dùng **Bipower Variation ($\text{BPV}_{20}$)** nhân tích hai bước liên tiếp $\frac{\pi}{2}|r_k||r_{k-1}|$: vì hai cú nhảy ngẫu nhiên hiếm khi xảy ra liên tiếp hai ngày cùng kiểu, $\text{BPV}$ lọc sạch cú giật râu để đo đúng độ rung nền thực sự, đồng thời tính ra **tỷ lệ nhảy giá $J_d$**.
- Khi $J_d$ cao (thị trường giật cục bất thường), bộ trộn Bayesian giảm trọng số các đường trung bình chậm và tăng trọng số cho **Bộ lọc Kalman hai trạng thái** ($x_{\text{lvl}}, x_{\text{vel}}$) — vốn chỉ cập nhật mạnh vận tốc khi sai số dự báo vượt ngưỡng $2.2\sigma$.
- Năm tín hiệu xu hướng cơ bản ($z_{21}, z_{50}, z_{200}, \text{TSMOM}_{21/63}, k_{\text{kal}}$) tự đấu thầu trọng số với nhau mỗi ngày dựa trên **Information Ratio ($\text{IR}$)** lịch sử của chính chúng — tín hiệu nào vừa kiếm được tiền ổn định gần đây thì trọng số phình ra bằng hàm mũ.

### Tầng 2 — Cổng Trễ `Schmitt` & Cầu Mượt `Cubic–Hermite` (Vì sao không dùng $u^{0.6}$?)
- Nếu dùng một ngưỡng cứng (ví dụ tín hiệu $>0$ mua $100\%$, $<0$ bán sạch), mỗi lần giá đi ngang quanh vạch `0` bot sẽ mua-bán liên tục làm phí giao dịch ăn mòn sạch tài khoản (*whipsaw*).
- BEDROCK tạo một **cổng trễ Schmitt**: phải đóng cửa **3 ngày liên tiếp** dưới vùng bear ($\theta_b - 0.05$) mới xác nhận thị trường gấu (`schmitt_bear = True`), và phải vượt hẳn lên $\theta_b + 0.12$ mới giải trừ.
- Tiếp đó, thay vì hàm lũy thừa $u^{0.6}$ (vốn có đạo hàm vọt lên $+\infty$ ngay sát $0^+$, làm vị thế giật cục khi mới nhú xu hướng), BEDROCK dùng đường cong **Cubic–Hermite** $H_p(u) = (1-p)(3u^2 - 2u^3) + p(2u - u^2)$. **Lean 4 đã chứng minh (`hermiteRamp_monotone_and_lipschitz2`)** rằng tốc độ đổi vị thế của hàm này bị chặn cứng không bao giờ vượt quá $2\times$ độ thay đổi tín hiệu!

### Tầng 3 — Bộ Chuyển Số Tự Động Giữa `Trend` và `Shannon` (`Laminar Gate` + `BOCPD`)
- Đứng trước câu hỏi: *"Thị trường hôm nay đang chạy một mạch (`laminar`) hay đang đi ngang lắc lư (`chop`)?"*, tầng này đo `ER` (tỷ lệ hiệu quả đường đi), `CI` (chỉ số độ rối) và `VR5` (tỷ số phương sai) để tạo xác suất $p_{\text{lam}} \in [0, 1]$:
  - $p_{\text{lam}} \to 1$: giữ tỷ trọng theo **xu hướng (`w_trend`)**.
  - $p_{\text{lam}} \to 0$: nếu tài sản đủ biến động ($\sigma_{\text{bpv}}\sqrt{T} > 18\%$), kéo trọng số về **`50%` (`w_chop`)** để gặt biến động theo đúng công thức Shannon!
- Song song đó, **BOCPD (Bayesian Online Changepoint Detection)** theo dõi rủi ro sập ($10$-day downside semivolatility). Nếu phiên gần nhất xuất hiện cú rơi vượt $2.2\sigma$, xác suất thay đổi chế độ $\lambda_d$ bật lên tới `0.18`, ép nền rủi ro co lập tức và cắt tỷ trọng spot xuống tối đa còn `0.25x` (`sc`) nếu cần thiết.

### Tầng 4 — Dải Băng Chống Mòn Phí `Leland` & Lý Do Cắt Bỏ `KERS_1H`
- Dù mục tiêu mới thay đổi, nếu lệch ít hơn băng thông trễ `Leland–Whalley–Wilmott` ($b_t$ tỉ lệ phi tuyến theo $\tau^{1/3}$ và sàn $2.5\tau$), BEDROCK **đứng im không giao dịch**. Ở các thị trường thuế siêu cao như CS2 skin ($\tau \ge 2\%$/chiều), băng trễ tự chuyển sang **cổng vĩ mô nhị phân** giữ tối thiểu `30–120` ngày mới đổi trạng thái.
- **Bài học thực nghiệm khi loại bỏ `KERS_1H`:** Phiên bản thử nghiệm ban đầu có thêm bộ dao động khung `1H` để bắt đỉnh đáy trong ngày. Nhưng khi chạy **Component Ablation**, bật `KERS_1H` làm tổng số lệnh BTC 5m nhảy vọt từ **`3,566` lên `4,798` lệnh (`+34.5%`)**, trong khi kết quả ở phí thực tế `10 bps` gần như đứng im (`34.13x -> 34.17x` ở `4%` APY; `27.54x -> 27.57x` ở `0%` APY). Vì vậy trong bản chính thức (`enable_1h_osc = False`), tầng `1H` đã bị **cắt vĩnh viễn** để giữ hệ thống gọn nhẹ và ít trượt giá nhất.

### Tầng 5 & 6 — Hai Tùy Chọn Mở Rộng (`MX` và `Aurum`)
- **`BEDROCK_MX` (Đòn bẩy có dây an toàn):** Chỉ được phép mượn thêm tiền (tối đa **`1.80x`**, đủ sống qua cú sập nến đột ngột tới $-55.5\%$) khi **cả 3 khóa mở cùng lúc**: (1) Lãi thực tế tích lũy vượt đường cơ sở $\ge +2\%$ (*House Cushion* — chỉ dùng tiền lãi để tăng ga, không lấy tiền gốc đi đánh bạc), (2) Half-Kelly trừ chi phí vay vẫn dương sau co rút Bayes, và (3) không nằm trong trạng thái nhảy giá hay bear.
- **`BEDROCK_Aurum`:** Dùng đúng phần tiền mặt nhàn rỗi `(1 - w_spot)` chạy song song thuật toán BEDROCK lên Vàng (`PAXG`/`GLD`). Trong bài kiểm định công bằng, mọi đối thủ cũng được trang bị đúng Vàng biến đổi tương ứng trên $1/P$, Núi và Thung lũng.

---

## 3. Lean 4 Chứng Minh Cái Gì (Và KHÔNG Chứng Minh Cái Gì)?

Nhiều bạn đọc dễ nhầm tưởng *"có code Lean 4 chứng minh toán = đảm bảo 10 năm tới chắc chắn có lãi"*. **Điều đó là SAI.**  
Trong [`proofs/BEDROCK.lean`](../proofs/BEDROCK.lean) (`0 sorry`), Lean 4 chứng minh **những bất biến toán học đúng với MỌI chuỗi giá bất kỳ**, bao gồm:
1. **Không bao giờ cháy tài khoản ở chế độ Spot (`spot_zero_ruin_pos`):** Miễn phí $\tau < 1$ và giá còn $> 0$, vốn bước sau $W_{t+1} > 0$ tuyệt đối. Ngược lại, dùng đòn bẩy $L > 1$ có điểm cháy chính xác $(L-1)/L$ (`margin_ruin_threshold`).
2. **Đường cong `Cubic–Hermite` mượt toàn cục (`hermiteRamp_monotone_and_lipschitz2`):** Đạo hàm luôn nằm trong $[0, 2]$, loại bỏ hoàn toàn hiện tượng giật cục tại biên dưới.
3. **Bản chất toán học của lợi nhuận không cần xu hướng dài hạn (`zero_drift_roundtrip_beats_hold`):** Trên một chu kỳ tăng $(1+u)$ rồi rơi về đúng vạch xuất phát $1/(1+u)$ (ôm lì hòa vốn `1.00x`), việc giữ tỷ trọng $w \in (0, 1)$ luôn tạo ra hệ số nhân $1 + \frac{w(1-w)u^2}{1+u} > 1$, và chỉ cần $\sigma^2 > 8 c_{\text{drag}}$ (`leland_breakeven_iff`) là thắng phí giao dịch.
4. **Và Lean 4 cũng chỉ thẳng điểm chết của BEDROCK (`pathwise_energy_conservation`):** Khi thị trường hoàn toàn đi ngang giật ngược âm (`2 * x1 * x2 < 0`, dạng dao động Ornstein–Uhlenbeck thuần túy), việc cắt lỗ bán đáy/mua đỉnh theo xu hướng sẽ **lỗ nặng hơn giữ 50/50** — và thực nghiệm Monte Carlo 20 năm chứng minh đúng y như vậy!

---

## 4. Kết Quả Thực Nghiệm Trung Thực (Ở Chế Độ Khắc Nghiệt `0% Cash APY`)

Nhiều backtest trên mạng giấu nhẹm việc cho tiền mặt nhàn rỗi ăn lãi suất cố định `4%/năm` (tự tạo sàn $1.04^{20} = 2.225\times$ trong 20 năm dù không đánh gì!). Ở đây chúng tôi tách sạch bảng **không lãi tiền mặt (`0% APY`)** và phí thực tế:

| Bối cảnh kiểm tra | `BEDROCK` (`0%` APY) | Đối thủ nổi bật nhất | Kết luận trung thực |
|---|---:|---|---|
| **BTC `5m` 9 năm (`10 bps` Taker, $P$)** | **`27.53x`** (Sh `1.17`, DD `44.8%`) | `Buy_Hold` `13.92x` (DD `84.0%`), `TSMOM` `8.08x`, `Shannon` `6.87x`, `DMN_LSTM19` `2.30x` | Thắng áp đảo về cả tổng vốn, Sharpe và giảm một nửa drawdown. |
| **BTC `5m` Chu kỳ Núi / Thung lũng (`0%`)** | **`64.13x`** / **`50.81x`** | `Buy_Hold` = `1.00x`, `TSMOM` `16.92x` / `24.24x` | Cứu vốn ở pha sập giúp nhân bội vốn ở pha còn lại (`p = 0.007`). |
| **Kiểm định thống kê (`stat_tests.py`)** | Sharpe `1.235` (`4%`) / `1.170` (`0%`) | `DSR(N=25) = 0.970` (`4%`) / `0.953` (`0%`), Hansen SPA `p = 1.000` | Thắng `DMN_LSTM19` ($p=0.025$) & `ONS_OLPS06` ($p=0.006$); riêng vs `Buy_Hold` trên $P$ (`0%` APY) là $p=0.081$. |
| **49 tài sản (`5–500 bps`, `0%` APY)** | **Median `2.93x`**, Sharpe **`0.69`**, `0/196` cháy | `Shannon` GeoMean **`3.92x`** (Med `2.57x`); `TSMOM` AvgDD **`42.1%`**; `1.5x Lev` cháy **`28/196`** | **BEDROCK dẫn đầu Median & Sharpe**, nhưng thua `Shannon` ở GeoMean vì các mã biến động cực đoan. |
| **Monte Carlo 20 năm (`0%` APY, giả lập)** | `DeMeaned_Boot`: **`19.62x`** · `Flat_OU_Chop`: **`0.08x`** | `Shannon`: `12.27x` (`Boot`) / **`2.04x` (`Flat_OU`)** | **Điểm yếu chí tử:** Nếu 20 năm tới đi ngang hoàn toàn (`OU chop`), BEDROCK mất `92%` vốn! |
| **Cổ phiếu tăng đều ít sập (`NVDA`, `SPY`)** | `NVDA`: `14.60x` · `SPY`: `2.41x` | `Buy_Hold`: **`65.22x` (`NVDA`)** · **`3.85x` (`SPY`)** | Cổ phiếu tăng thẳng ít gãy luôn có lợi cho người ôm lì 100%. |

---

## 5. Thử Nghiệm Tốc Độ & Sức Chứa Thanh Khoản (`ADV Market Impact`)

Backtest phí cố định thường giấu một câu hỏi chết người: *"Đánh `$10,000` thì thắng `27x`, vậy bỏ `$10,000,000` hay `$100,000,000` vào có bị trượt giá làm chết chiến lược không?"*  
Bảng dưới đây áp dụng định luật **Square-Root Market Impact** ($\Delta p = \tau_0 + 0.5\sigma_d\sqrt{\text{order}/\text{ADV}_{20}}$) và khóa trần không được giao dịch quá `2%` (`BTC`) hoặc `5%` (`49 tài sản`) tổng thanh khoản ngày:

- **Sức chứa trên BTC Spot (`10 bps` + Impact, `0%` APY):**
  - `$10k` $\to$ **`25.24x`** (`+0.35 bps` trượt giá)
  - `$100k` $\to$ **`24.60x`** (`+1.11 bps`)
  - `$1M` $\to$ **`22.77x`** (`+3.42 bps`)
  - **`$10M` $\to$ `15.36x` (Sharpe `1.01`, `+8.75 bps`) — vẫn vượt `Buy_Hold` (`13.92x`)!**
  - `$50M` $\to$ tụt về `8.75x` (`+13.57 bps`), `$250M` $\to$ `4.88x` (`+18.82 bps`). Như vậy ngưỡng thanh khoản đẹp cho BTC nằm trong tầm **`$10M–$20M`**.
- **Sức chứa trên 49 tài sản phân rã theo lớp thanh khoản (`0%` APY):**
  - **Cổ phiếu lớn / ETF / Vàng (`SPY`, `NVDA`, `PAXG`, $N=13$):** gần như không suy suyển từ `$10k` (`2.68x`) tới `$10M` (`2.56x`, trượt thêm chỉ `+2.7 bps`).
  - **Crypto vốn hóa lớn ($N=9$):** giữ vững từ `$10k` (`24.29x`) tới `$1M` (`19.54x`) và giảm xuống `14.38x` ở `$10M`.
  - **Meme / NFT / CS2 Skin ($N=27$):** trượt giá nhảy từ `+16.9 bps` (`$10k`) lên **`+40.3 bps` (`$10M`)**, kéo Median về **`1.01x`** (hòa vốn!). Điều này khẳng định thẳng: nhóm meme thanh khoản mỏng và skin game **chỉ hiệu quả với tài khoản nhỏ (`$10k–$100k`)**.
- **Tốc độ tính toán (`Runtime Benchmark` sau JIT warmup):** Xử lý toàn bộ **974,857 nến BTC 5m** trong **`1.15 giây`**, và toàn bộ **49 tài sản** trong **`2.84 giây` (`58 ms/tài sản`)** — nhẹ hơn đáng kể so với mạng Deep Momentum `DMN_LSTM19` trên PyTorch (`3.94 giây`, `80.4 ms/tài sản`).

---

## 6. Tự Chạy Lại Trên Máy Bạn Trong 1 Phút

```powershell
# Kiểm chứng toàn bộ định lý Lean 4 (0 sorry)
lean proofs/BEDROCK.lean

# Chạy bộ test tự động kiểm tra DCA và động cơ khớp lệnh
python verify_warm_start_continuity.py
python tests/test_bedrock_dca.py
python -m unittest discover -s tests -v

# Chạy lại thí nghiệm SOTA, kiểm định thống kê và thanh khoản ADV / Runtime
python run_sota_benchmarks.py
python run_capacity_and_runtime_audit.py
```

Hoặc mở giao diện web tương tác để tự nhập ngày bắt đầu, số vốn ban đầu và dòng tiền nạp thêm hàng tháng trên toàn bộ 49 tài sản:
```powershell
python live_replay_ui/server.py
```
