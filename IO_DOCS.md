# ENEX Analysis Engine - 입출력 인터페이스 문서

이 문서는 ENEX Analysis Engine의 모든 컴포넌트 클래스와 함수의 상세한 입출력 인터페이스를 설명합니다.

## 목차

1. [유틸리티 함수](#유틸리티-함수)
2. [정적 시스템 모델](#정적-시스템-모델)
3. [동적 시스템 모델](#동적-시스템-모델)
4. [보조 함수](#보조-함수)

---

## 유틸리티 함수

### `calc_util.py` 모듈

#### 온도 변환

##### `C2K(C)`
섭씨 온도를 켈빈 온도로 변환합니다.

**입력:**
- `C` (float): 섭씨 온도 [°C]

**출력:**
- `float`: 켈빈 온도 [K]

**수식:**
$$T_K = T_C + 273.15$$

##### `K2C(K)`
켈빈 온도를 섭씨 온도로 변환합니다.

**입력:**
- `K` (float): 켈빈 온도 [K]

**출력:**
- `float`: 섭씨 온도 [°C]

**수식:**
$$T_C = T_K - 273.15$$

#### 시간 변환 상수

다음 상수들이 제공됩니다:

- `h2s = 3600`: 시간을 초로 변환
- `s2h = 1/3600`: 초를 시간으로 변환
- `d2h = 24`: 일을 시간으로 변환
- `h2d = 1/24`: 시간을 일로 변환
- `m2s = 60`: 분을 초로 변환
- `s2m = 1/60`: 초를 분으로 변환

**사용 예시:**
```python
from enex_analysis.tmhp import calc_util as cu

time_hours = 2.5
time_seconds = time_hours * cu.h2s  # 9000 초
```

#### 길이 변환 상수

- `m2cm = 100`: 미터를 센티미터로 변환
- `cm2m = 1/100`: 센티미터를 미터로 변환
- `m2mm = 1e3`: 미터를 밀리미터로 변환
- `mm2m = 1e-3`: 밀리미터를 미터로 변환

#### 에너지/전력 변환 상수

- `J2kWh = 1/3.6e6`: 줄을 킬로와트시로 변환
- `kWh2J = 3.6e6`: 킬로와트시를 줄로 변환
- `W2kW = 1e-3`: 와트를 킬로와트로 변환
- `kW2W = 1e3`: 킬로와트를 와트로 변환

#### 부피 변환 상수

- `m32L = 1e3`: 세제곱미터를 리터로 변환
- `L2m3 = 1e-3`: 리터를 세제곱미터로 변환

---

## 정적 시스템 모델

### `ElectricBoiler`

전기 히터를 사용하는 온수 보일러 시스템을 모델링합니다. 시스템은 온수 탱크와 혼합 밸브로 구성됩니다.

#### 입력 파라미터 (`__post_init__`)

**온도 파라미터 [°C]:**
- `T_w_tank` (float, 기본값: 60): 탱크 내 온수 온도
- `T_w_sup` (float, 기본값: 10): 공급수 온도
- `T_w_serv` (float, 기본값: 45): 사용 온수 온도
- `T0` (float, 기본값: 0): 기준 온도 (환경 온도)

**유량 파라미터:**
- `dV_w_serv` (float, 기본값: 1.2): 사용 유량 [L/min]

**탱크 기하학적 파라미터:**
- `r0` (float, 기본값: 0.2): 탱크 내부 반경 [m]
- `H` (float, 기본값: 0.8): 탱크 높이 [m]

**탱크 열적 파라미터:**
- `x_shell` (float, 기본값: 0.01): 쉘 두께 [m]
- `x_ins` (float, 기본값: 0.10): 단열재 두께 [m]
- `k_shell` (float, 기본값: 25): 쉘 열전도율 [W/mK]
- `k_ins` (float, 기본값: 0.03): 단열재 열전도율 [W/mK]
- `h_o` (float, 기본값: 15): 전체 열전달 계수 [W/m²K]

#### 출력 속성 (`system_update()` 후)

**계산된 유량:**
- `dV_w_sup_tank` (float): 탱크로 공급되는 유량 [m³/s]
- `dV_w_sup_mix` (float): 혼합 밸브로 공급되는 유량 [m³/s]
- `alp` (float): 유량 비율 [-]

**에너지 항목:**
- `E_heater` (float): 전기 히터 입력 전력 [W]
- `Q_w_tank` (float): 탱크에서 나가는 열전달률 [W]
- `Q_w_sup_tank` (float): 탱크로 들어가는 열전달률 [W]
- `Q_l_tank` (float): 탱크 열손실 [W]
- `Q_w_serv` (float): 사용 온수의 열전달률 [W]

**엑서지 효율:**
- `X_eff` (float): 전체 엑서지 효율 [-]

**밸런스 딕셔너리:**
- `energy_balance` (dict): 에너지 밸런스 (서브시스템별)
- `entropy_balance` (dict): 엔트로피 밸런스 (서브시스템별)
- `exergy_balance` (dict): 엑서지 밸런스 (서브시스템별)

**밸런스 구조:**
```python
balance = {
    "subsystem_name": {
        "in": {"term1": value1, "term2": value2, ...},
        "out": {"term3": value3, ...},
        "con": {"term4": value4, ...},  # exergy만 해당
        "gen": {"term5": value5, ...}   # entropy만 해당
    }
}
```

#### 물리적 의미

전기 보일러 시스템의 에너지 밸런스:

$$E_{heater} + Q_{w,sup,tank} = Q_{w,tank} + Q_{l,tank}$$

엑서지 소멸은 엔트로피 생성과 관련됩니다:

$$X_c = T_0 \cdot S_g$$

---

### `GasBoiler`

가스 보일러의 성능 계산 및 동적 시뮬레이션을 수행하는 고급 모델입니다. (저탕조 없이 직접 급탕 공급)

#### 정적/동적 해석 메서드
- `analyze_steady(T0, dV_w_serv, return_dict=True)`: 주어진 외기온도와 온수 수요에서 정상상태 해석
- `analyze_dynamic(simulation_period_sec, dt_s, schedule_entries, T0_schedule, ...)`: 스케줄을 통한 동적 시뮬레이션 수행 및 결과 저장

#### 주요 출력 속성 (결과 DataFrame 내)
- **에너지 항목**: `E_NG` (가스 입력), `Q_exh` (배기 손실), `Q_comb_w` (수측 열전달)
- **엑서지 항목**: `X_NG`, `X_exh`, `X_c_comb` (연소실 엑서지 파괴)

---

### `AirSourceHeatPumpBoiler`

공기원 히트펌프 보일러의 성능을 계산하며, `scipy.optimize`를 통한 최적 운전점 탐색과 `CoolProp`을 활용한 정밀한 냉매 물성치(과열도/과냉각도 고려)를 지원하는 고급 모델입니다.

#### 정적/동적 해석 메서드
- `analyze_steady(T_tank_w, T0, dV_w_serv, Q_cond_load, return_dict=True)`: 압축기 운전 주파수 및 팬 속도를 최적화하여 정상상태 성능 도출
- `analyze_dynamic(...)`: 시계열 환경/부하 데이터 기반 동적 시뮬레이션

#### 주요 출력 속성
- **에너지 항목**: `E_cmp` (압축기 전력), `E_fan_ou` (팬 전력), `Q_cond_load` (응축기 열전달) 
- **엑서지 항목**: 압축기, 응축기, 증발기 팽창밸브 각 구간의 엑서지 파괴량 (postprocess_exergy 메서드를 통해 표출)
- **성능 지표**: `COP`

---

### `SolarAssistedGasBoiler`

태양열 집열기와 가스 보일러를 결합한 시스템을 모델링합니다.

#### 입력 파라미터

**태양열 파라미터:**
- `alpha` (float, 기본값: 0.95): 집열기 흡수율 [-]
- `I_DN` (float, 기본값: 500): 직달 일사량 [W/m²]
- `I_dH` (float, 기본값: 200): 확산 일사량 [W/m²]
- `A_stc` (float, 기본값: 2): 태양열 집열기 면적 [m²]

**열전달 파라미터:**
- `h_r` (float, 기본값: 2): 공기층 복사 열전달 계수 [W/m²K]
- `x_air` (float, 기본값: 0.01): 공기층 두께 [m]
- `x_ins` (float, 기본값: 0.05): 단열재 두께 [m]
- `k_ins` (float, 기본값: 0.03): 단열재 열전도율 [W/mK]

**온도 파라미터 [°C]:**
- `T_w_comb` (float, 기본값: 60): 연소실 온수 온도
- 기타: `GasBoiler`와 동일

#### 출력 속성

**태양열 관련:**
- `Q_sol` (float): 태양열 흡수 열전달률 [W]
- `T_w_stc_out` (float): 집열기 출구 온수 온도 [K]
- `T_stc` (float): 집열기 평균 온도 [K]
- `Q_l` (float): 집열기 열손실 [W]

**엑서지 항목:**
- `X_sol` (float): 태양열 엑서지 [W]
- `X_c_stc` (float): 집열기 엑서지 소멸 [W]

**밸런스:** 서브시스템별로 구성 (태양열 패널, 연소실, 혼합 밸브)

#### 물리적 의미

태양열의 엔트로피는 다음 식으로 계산됩니다:

$$S_{sol} = k_D \cdot I_{DN}^{0.9} + k_d \cdot I_{dH}^{0.9}$$

여기서 $k_D = 0.000462$, $k_d = 0.0014$는 엔트로피 계수입니다.

---

### `GroundSourceHeatPumpBoiler`

지열원 히트펌프 보일러의 성능을 계산하는 모델입니다. g-function을 기반으로 한 지중 열교환기(Borehole) 모델링과 사이클 최적 운전점 탐색 기능을 포함합니다.

#### 정적/동적 해석 메서드
- `analyze_steady(T_tank_w, T_b_f_in, dV_mix_w_out, ...)`: 지열 루프 온도 조건에서 히트펌프 정상상태 해석
- `analyze_dynamic(...)`: g-function 중첩 원리를 적용한 지중 온도 변화 및 장기 동적 시뮬레이션

#### 주요 출력 속성
- **에너지 항목**: `E_cmp`, `E_pmp` (지중 순환 펌프), `Q_evap`, `Q_cond`
- **지중 상태**: `T_b_f_in`, `T_b_f_out` (지중 루프 입출구 온도), `T_b_wall` (보어홀 벽면 온도)
- **엑서지 항목**: 지중열교환기 및 사이클 각 콤포넌트들의 엑서지 파괴량

---

### `AirSourceHeatPump_cooling`

공기원 히트펌프 냉방 시스템을 모델링합니다(`enex_analysis.enex_engine`, 경험 COP 상관식 `tmhp.cop.calc_ASHP_cooling_COP`).
입력 온도는 °C 로 두고, 실내외 출구·냉매 온도는 접근 온도차(`dT_*`)로 `system_update()` 를 부를 때마다 현재 입력에서 다시 계산합니다.
켈빈 값은 `*_K` 속성(`T0_K`, `T_a_int_out_K` 등)에 따로 둡니다. 그래서 같은 인스턴스로 다시 불러도 결과가 같습니다.

모든 스칼라 입력은 `system_update()` 시작 때 Python `float` 로 바뀝니다(NumPy `float16`·`float32`·`float64`·정수는 같은 값의 Python float 와 같은 결과를 내고, `bool`·`None`·문자열·복소수·배열과 NumPy `timedelta64`·`datetime64` 는 `TypeError` 이고, float64 범위를 넘는 정수(`10**400`)는 속성 이름을 담은 `ValueError` 입니다. 기간은 어떤 단위로도 수가 아닙니다: `timedelta64(500, "ns")` 는 500 초 또는 이름 없는 `TypeError` 가 되었습니다). 냉매 온도차는 섭씨 냉매 온도의 차이므로 1e-15 K 도 온도차이고, 정확히 0 이면 `ValueError` 입니다. 변환 뒤 모든 스칼라 입력은 유한해야 하며, NaN 이나 무한대는 `Off` 분기보다 먼저 속성 이름을 담은 `ValueError` 로 거부됩니다(`simulate_ashp_step` 은 이를 `Error` 행으로 돌려줍니다). 예전에는 무한대 외기온이 NaN 엑서지의 Off 행을, 무한대 부하가 전력 무한대·실내 유량 0 의 Cooling 행을 성공으로 돌려주었습니다. `COP_ref` 만은 예외로, 히트펌프가 돌 때에만 COP 검사가 확인합니다: Off 는 COP 상관식을 계산하지 않으므로 `COP_ref` 를 쓰지도 검사하지도 않고, 운전 중 NaN·무한대 `COP_ref` 와 0 이하의 유한한 `COP_ref` 는 원인을 `COP_ref` 로 밝힌 `ValueError` 입니다. 정격 용량 `Q_r_max` 는 Off 를 포함해 양수여야 합니다(아니면 `ValueError`). 예전에는 음수 용량이 부분부하율 하한 0.2 로 잘려 오류 없이 냉방 COP 2.69·난방 COP 3.77 을 냈습니다.

#### 입력 파라미터

**팬 파라미터:**
- `fan_int` (dict, 기본값: `Fan().fan1`): 내부 유닛 팬 곡선
- `fan_ext` (dict, 기본값: `Fan().fan2`): 외부 유닛 팬 곡선

**성능 파라미터:**
- `Q_r_max` (float, 기본값: 20000): 최대 냉방 용량 [W]
- `COP_ref` (float, 기본값: 4): 기준 COP [-]

**온도 파라미터 [°C]:**
- `T0` (float, 기본값: 32): 외기 온도이자 엑서지 기준 온도
- `T_a_room` (float, 기본값: 20): 실내 공기 온도

**접근 온도차 [K] (양수, 냉매 쪽이 공기 쪽보다 커야 함):**
- `dT_a_int` (기본값: 10): 실내 공기 − 내부 유닛 공기 출구 → `T_a_int_out = T_a_room − dT_a_int`
- `dT_r_int` (기본값: 15): 실내 공기 − 내부 유닛 냉매 → `T_r_int = T_a_room − dT_r_int`
- `dT_a_ext` (기본값: 10): 외부 유닛 공기 출구 − 외기 → `T_a_ext_out = T0 + dT_a_ext`
- `dT_r_ext` (기본값: 15): 외부 유닛 냉매 − 외기 → `T_r_ext = T0 + dT_r_ext`

**부하 파라미터:**
- `Q_r_int` (float, 기본값: 6000): 내부 유닛에서 냉매가 흡수하는 열량(코일 총 냉방량, COP 상관식의 부하) [W]. 0 이상이어야 하고, 0 이면 Off 입니다.

#### 출력 속성

**에너지 항목:**
- `COP` (float): 계산된 COP [-]
- `E_cmp` (float): 압축기 입력 전력 [W]
- `E_fan_int`, `E_fan_ext` (float): 내부·외부 팬 입력 전력 [W]
- `E_tot` (float): 총 입력 전력 `E_fan_int + E_cmp + E_fan_ext` [W]
- `Q_r_ext` (float): 외부 유닛에서 냉매가 내놓는 열량 [W]
- `Q_a_int` (float): 실내 공기에서 실제로 뺀 순열량 `Q_r_int − E_fan_int` [W] (팬 열은 실내 공기로 들어감)
- `Q_a_ext` (float): 외기가 받는 열량 `Q_r_ext + E_fan_ext` [W]
- `dV_int`, `dV_ext` (float): 내부·외부 유닛 공기 유량 [m³/s]. 공기 엔탈피 변화가 코일 열량 + 팬 동력과 같도록 풉니다.
- `COP_sys` (float): `Q_r_int / E_tot` [-]
- `hp_is_on` (bool): Off 이면 False

**엑서지 항목:**
- `X_r_int`, `X_r_ext` (float): 내부·외부 코일에서 냉매 열이 나르는 엑서지 [W]
- `X_a_int_in`, `X_a_int_out`, `X_a_ext_in`, `X_a_ext_out` (float): 공기 흐름 엑서지 [W]
- `X_c_int`, `X_c_r`, `X_c_ext` (float): 내부 유닛·냉매 루프·외부 유닛 엑서지 파괴 [W]
- `X_c_exh` (float): 외부 유닛 배기 공기가 외기와 섞이며 잃는 엑서지 `X_a_ext_out − X_a_ext_in` [W]
- `X_in`, `X_out`, `X_c` (float): 입력(전력 합), 제품(실내 공기 엑서지 증가), 총 파괴 `X_in − X_out` [W]. `X_c = X_c_int + X_c_r + X_c_ext + X_c_exh`
- `X_eff` (float): 엑서지 효율 `X_out / X_in` [-]

**밸런스 (`exergy_balance`):** 내부 유닛, 냉매 루프, 외부 유닛, 배기 공기 혼합. 입구 공기 엑서지는 각 유닛의 `in` 에 있고, 각 항목은 `in − con − out = 0` 으로 닫힙니다.

**Off 와 오류:**
- `Q_r_int = 0` 이면 히트펌프를 계산하지 않고 운전 출력(동력·유량·`COP`·`COP_sys`·`X_eff`·엑서지)이 모두 0 입니다(NaN 없음). 입력값(쓰지 않는 `COP_ref` 포함: NaN 을 넣으면 NaN 그대로)과 유도 온도는 값을 유지합니다. 음수 `Q_r_int` 는 `ValueError`.
- 유한한 입력에서 나온 유도 온도(실내기·실외기 출구, 냉매 온도와 그 켈빈 값)가 float64 를 넘쳐 유한하지 않으면 Off 를 포함해 그 이름과 입력을 담은 `ValueError` 입니다(예전에는 냉방 Off `T0 = 1e308` °C, `dT_a_ext = 9e307`, `dT_r_ext = 1e308` 이 출구·냉매 온도 `inf` 의 Off 행이었습니다). 운전 중 공기 엑서지는 `x = (T − T0)/T0_K` 로 `c_a·ρ_a·dV·T0_K·(x − log1p(x))` 를 계산합니다. `x ≤ −0.5` 이면 `1 + x` 가 온도비 `T_K/T0_K` 의 자릿수를 잃으므로 그 비의 로그를 직접 써서 `x − ln(T_K/T0_K)` 로 계산합니다(예전에는 냉방 `T0 = 2e17` °C, `Q_r_int = 1e-13` W 가 `X_eff = 1.794` 를 냈습니다. 바른 값은 0.8404). `x` 가 유한해도 엑서지 곱이 넘치면 그 공기 흐름과 유량, 온도, `x` 를 밝힌 `ValueError` 입니다(냉방 `T_a_room = 1e306` °C, `dT_r_int = 1e306` K, `COP_ref = 2e304` 는 COP 0.7626 에서 실내기 두 공기 엑서지가 inf, `X_c_int`·`X_c`·`X_eff` 가 NaN 인 채 엑서지 수지까지 낸 성공이었습니다). 운전 출력, 냉매·공기 엑서지, 구성요소별 엑서지 항, `X_eff` 가 모두 유한해야 엑서지 결과를 냅니다. 아니면 처음 유한하지 않은 값의 이름과 식을 밝힌 `ValueError` 이고, 엑서지 결과(냉매 엑서지 `X_r_*`, 공기 엑서지 `X_a_*`, 구성요소별 항, `X_eff`, `exergy_balance`)는 하나도 남지 않습니다. 그 실행이 구한 유도 온도와 운전 출력은 남습니다. 압축기·두 팬 전력이 모두 float64 의 가장 작은 값 아래로 내려가 0 W 이면(냉방 `T_a_room = 2e-20`, `dT_r_int = 1e-20`, `dT_a_int = 5e-21`, `T0 = 1e-20`, `dT_r_ext = 1e-20`, `dT_a_ext = 5e-21` °C·K, `COP_ref = 1e20`, `Q_r_int = 1e-305` W 는 COP 1.59e20; 같은 온도의 난방 `Q_r_int = 5e-324` W) `COP_sys` 의 분모가 0 이라는 것과 세 전력을 밝힌 `ValueError` 입니다(예전에는 이름 없는 `ZeroDivisionError`).
- 상관식이 물리적으로 불가능한 COP 를 내면 원인과 입력값을 담은 `ValueError` 를 냅니다. 냉방과 난방은 같은 검사를 거칩니다: 상관식 계산이 float64 를 넘칠 때(난방 `T0 = 1e200` °C 는 `OverflowError` 가 아니라 입력값을 담은 `ValueError` 이고, `simulate_ashp_step` 은 `Error` 행으로 돌려줍니다), 운전 중인 냉방의 유한한 `COP_ref` 가 0 이하일 때(상관식이 쓰기 전에 `COP_ref` 를 밝혀 거부합니다; 예전에는 실내 −15 °C, 외기 0 °C, 6000 W, `COP_ref = −0.5` 에서 음의 온도 계수와 부호가 상쇄되어 COP 3.18 을 돌려줬습니다), 상관식 분모가 0 이 되어 COP 가 유한하지 않을 때(예: 실내 10 °C, 외기 −38 °C 냉방), 냉방 COP ≤ 0, 냉매 온도차(냉방은 `T_r_ext − T_r_int`)가 0 이하라 Carnot COP 가 정의되지 않을 때(운전 중인 냉방은 `T0 ≤ T_a_room − dT_r_int − dT_r_ext` 일 때로, 실내 20 °C 와 기본 오프셋에서 외기 ≤ −10 °C; 실내 15 °C 에서는 외기 −10 °C 도 COP 8.03 으로 계산되고, 실내 25 °C 에서는 −9.9 °C 도 거부됩니다), 냉매 온도 사이 Carnot COP 초과. Carnot COP 와 같은 값은 받아들입니다.
- 송풍량은 팬 카탈로그 범위 `[0, 최대 유량]` 에서 공기 열수지를 만족하는 가장 낮은 유량입니다. 수지가 한 점에서만 맞는 접점(이중근)도 찾습니다. 수지의 잔차가 `tol(dV) = 16·eps·(|Q_coil| + E_fan + c_a·ρ_a·ΔT·dV)` 이내이면 만족한 것으로 보고, 그 안에서 가장 낮은 유량을 돌려줍니다. 접점 근처에서는 정확한 피팅 다항식에 근이 없는 분기점이 선택될 수 있고, 그 잔차는 최대 `tol(dV)` 입니다(수백 W 에서 약 1e-12 W; 아핀 구간 정확한 극대보다 32 ulp 높게 만든 부하에서 4.5e-13 ~ 9.0e-13 W 모자랐지만 분기점 유량을 돌려줍니다). 팬 계수는 플랫폼마다 약 1e-9 달라지므로 접점에서 정확한 근이 존재하는지는 안정한 성질이 아니고, 항 크기의 1e-9 만큼 모자란 부하는 거부합니다. 분기 구간 안의 근은 상대 허용오차만으로(`rtol = 4·eps`, 절대 `xtol` 은 가장 작은 양의 정규 부동소수) 구하므로 일반 근도 같은 상한 `|r(dV)| ≤ tol(dV)` 를 만족합니다(예전 절대 `xtol = 1e-15` 에서는 기본 난방 100 W 의 실내 잔차가 상한 7.1e-13 W 의 4배인 2.885e-12 W 였고, 1e-12 W 부하는 균형 유량 8.1e-17 m³/s 대신 0 을 돌려주었습니다). 그래도 상한을 넘는 근은 분기 구간에서 이분법으로 상한 안까지 좁히고, 어떤 유량도 만족하지 못하면 `ValueError` 입니다. 항의 합이 1.8e308 W 를 넘으면 각 항에 `16·eps`(2의 거듭제곱이라 곱셈이 정확)를 먼저 곱한 뒤 더하므로 상한은 inf 가 되지 않습니다. 예전에는 냉방 `COP_ref = 4.2e-305`, `dT_a_ext = 1e304`, `dT_r_ext = 1.1e304` 에서 상한이 inf 가 되어, 실외 열 1.686e308 W 에 1.07e308 W 모자란 5 m³/s 를 해로 돌려주었습니다(바르게 잰 상한은 8.18e293 W). 이제는 카탈로그 범위의 유량으로 나를 수 없다는 `ValueError` 입니다. 운반 열 `c_a·ρ_a·ΔT·dV` 가 넘쳐 +inf 가 된 잔차는 공기가 코일 열보다 더 나른다는 구간 끝 표시로만 쓰고, Brent 법 전에 이분법으로 잔차가 유한한 끝을 찾습니다(오프셋 4e304·4.4e304 K 는 0.8 m³/s 대신 3.4237 m³/s, 6e304·6.6e304 K 는 2.2825 m³/s). 코일 열이 float64 최댓값 근처라 근 옆에서 운반 열이 넘치면, 이분이 이웃한 두 실수까지 가도 유한한 위 끝이 없을 수 있습니다. 그때는 낮은 쪽 이웃의 잔차가 허용오차 안이어도 `ValueError` 로 거부합니다(냉방 `Q_r_int = Q_r_max = 500` W, `COP_ref = 2.45314392900419e-306`, `dT_a_ext = 3e304` K, `dT_r_ext = 3.3e304` K: 실외 코일 열 1.7977e308 W, 4.867345273259054 m³/s 의 잔차 −2.0e292 W 는 허용오차 1.3e294 W 안이지만 다음 실수에서 운반 열이 inf). 유한하지 않은 잔차나 상한을 수지가 맞은 증거로 받지 않습니다. 항과 상한이 유한한 보통 부하의 계산은 그대로입니다. 코일 열량이나 공기 온도 변화가 NaN·무한대이면 `ValueError` 입니다.
- `system_update()` 는 시작할 때 이전 계산의 결과(유도 온도와 그 켈빈 값, `hp_is_on`, 운전 출력, 엑서지 항목, `X_eff`, `exergy_balance`)를 모두 지웁니다(난방도 같습니다). 그래서 계산이 실패하면 그 계산이 현재 입력으로 구한 값만 남고 `X_eff` 와 `exergy_balance` 는 없습니다. 예전에는 냉방을 한 번 계산한 뒤 `T0 = 1e20` °C, `COP_ref = 0.01`, `Q_r_int = 1e-18` W 로 다시 계산하면 공기 엑서지에서 실패하면서도, 새 `COP = 6.05e-21` 옆에 첫 계산의 `X_eff = 0.166` 과 `X_a_int_in = 143` W 가 남았습니다(그 입력은 이제 온도비로 공기 엑서지를 구해 성공합니다).

---

### `AirSourceHeatPump_heating`

공기원 히트펌프 난방 시스템을 모델링합니다(경험 COP 상관식 `tmhp.cop.calc_ASHP_heating_COP`). 구조와 규약은 냉방과 같고 열 방향만 반대입니다.

#### 입력 파라미터

**온도 파라미터 [°C]:**
- `T0` (float, 기본값: 0): 외기 온도이자 엑서지 기준 온도
- `T_a_room` (float, 기본값: 20): 실내 공기 온도

**접근 온도차 [K]:**
- `dT_a_int` (기본값: 10): `T_a_int_out = T_a_room + dT_a_int`
- `dT_r_int` (기본값: 15): `T_r_int = T_a_room + dT_r_int`
- `dT_a_ext` (기본값: 10): `T_a_ext_out = T0 − dT_a_ext`
- `dT_r_ext` (기본값: 15): `T_r_ext = T0 − dT_r_ext`

**부하 파라미터:**
- `Q_r_int` (float, 기본값: 6000): 내부 유닛에서 냉매가 내놓는 열량(코일 총 난방량) [W]. 0 이면 Off.
- `Q_r_max` (float, 기본값: 20000): 최대 난방 용량 [W]

#### 출력 속성

냉방과 같은 이름입니다. 다른 점은 다음과 같습니다.

- `Q_a_int = Q_r_int + E_fan_int`: 실내 공기에 전달되는 순열량 [W]
- `Q_a_ext = Q_r_ext − E_fan_ext`: 외기에서 빼는 순열량 [W]
- 난방 COP 가 1 미만이거나 Carnot COP 를 넘으면 `ValueError` 를 냅니다. 예: 외기 −20 °C, 20 kW 에서 상관식 COP 는 −0.38 입니다.
- COP = 1 은 받아들입니다. 압축기 일이 모두 실내 열이 되고(`E_cmp = Q_r_int`), 외부 코일 열 `Q_r_ext` 는 0 이므로 외부 유닛 송풍량과 팬 동력도 0 입니다. 예: 외기 −35 °C, `Q_r_int = 7829.0179185593` W.

---

### `GroundSourceHeatPumpEmpirical`

지열 히트펌프 냉난방 통합 모델입니다. `enex_analysis.enex_engine.GroundSourceHeatPumpEmpirical` 은
`tmhp.gshp_empirical.GroundSourceHeatPumpEmpirical` 과 **같은 클래스**입니다(enex 는 다시 내보내기만 함).
COP 는 EnergyPlus WaterToAir EquationFit 상관식, 지중 응답은 pygfunction g-function 과 시간 중첩으로 계산합니다.

- 입력: dataclass 필드(`H_b`, `D_b`, `r_b`, 배관·그라우트·지반 물성, `T_g` [°C], `dV_f` [L/min], `Q_rated_cooling`, `Q_rated_heating`, `E_pmp`, `dt_hours`, `sim_hours`)와 스텝마다 넣는 `Q_r_iu` [W](양수 냉방, 음수 난방, 0 Off), `T0` [°C].
- 사용: `Q_r_iu`, `T0` 를 넣고 `system_update()` 를 스텝마다 부릅니다.
- 입출력의 전체 목록은 TMHP 문서와 `tmhp/src/tmhp/gshp_empirical.py` 를 따릅니다.

**이름 주의:**
- 옛 이름 `enex_engine.GroundSourceHeatPump` 는 같은 모델을 만들지만 생성할 때 `DeprecationWarning` 을 냅니다.
- 같은 이름의 `tmhp.GroundSourceHeatPump` 는 CoolProp 냉매 사이클 모델로, **다른 모델**입니다.
- 옛 단일 모드 클래스 `GroundSourceHeatPump_cooling`, `GroundSourceHeatPump_heating` 은 핀한 TMHP 의 COP 함수 서명과 맞지 않아 실행되지 않았고, 삭제했습니다.

---

### `ElectricHeater`

전기 히터의 동적 열전달을 모델링합니다. 시간에 따른 온도 변화를 계산합니다.

#### 입력 파라미터

**히터 재료 특성:**
- `c` (float, 기본값: 500): 비열 [J/kgK]
- `rho` (float, 기본값: 7800): 밀도 [kg/m³]
- `k` (float, 기본값: 50): 열전도율 [W/mK]

**기하학적 파라미터:**
- `D` (float, 기본값: 0.005): 두께 [m]
- `H` (float, 기본값: 0.8): 높이 [m]
- `W` (float, 기본값: 1.0): 너비 [m]

**전기 입력:**
- `E_heater` (float, 기본값: 1000): 히터 입력 전력 [W]

**온도 파라미터 [°C]:**
- `T0` (float, 기본값: 0): 기준 온도
- `T_mr` (float, 기본값: 15): 방 표면 온도
- `T_init` (float, 기본값: 20): 히터 초기 온도
- `T_a_room` (float, 기본값: 20): 실내 공기 온도

**복사 특성:**
- `epsilon_hs` (float, 기본값: 1): 히터 표면 방사율 [-]
- `epsilon_rs` (float, 기본값: 1): 방 표면 방사율 [-]

**시간 파라미터:**
- `dt` (float, 기본값: 10): 시간 간격 [s]

스칼라 입력은 `system_update()` 시작 때 Python `float` 로 바뀝니다(실수가 아니면 `TypeError`). 그 뒤 모든 스칼라 입력은 유한해야 하고, `E_heater` 와 `dt` 는 양수, `T0`·`T_mr`·`T_init`·`T_a_room` 은 절대영도보다 높아야 합니다(아니면 속성 이름을 담은 `ValueError`; 예전에는 `dt = inf` 가 NaN 시각의 이력을, `T0 = -280` °C 가 음수 엑서지 파괴를 돌려주었습니다). 물성 `c`·`rho`·`k` 와 치수 `D`·`H`·`W` 는 양수, 방사율 `epsilon_hs`·`epsilon_rs` 는 [0, 1] 이어야 하며, 전도도를 유도하기 전에 속성 이름을 담은 `ValueError` 로 거부합니다(예전에는 `k = -0.05` 가 음수 엔트로피 생성을, `D = 0` 이 `ZeroDivisionError` 를, `epsilon_hs = -0.1` 이 `OverflowError` 를 냈고 음의 `rho`·`c` 와 `epsilon_rs = 1.5` 는 성공으로 반환되었습니다). 수지식의 유도량(`C = c·rho`, `A`, `V`, `K_cond = k/(D/2)`, `C·V/dt`, `A·K_cond`)이 유한한 양의 float64 가 아니면 계산 전에 그 유도량과 입력을 담은 `ValueError` 입니다(예전에는 `k = 1e308`, `c = 1e308`, `dt = 5e-324` 가 예외 없이 inf 가 되어 Brent 법이 구간 끝의 NaN 만 알렸습니다). Python 이 inf 대신 예외를 내는 경우도 `ValueError` 입니다. `D = 5e-324` 의 0 나누기는 입력값을 나열하고, 넘치는 4제곱은 그 값의 이름을 밝힙니다: `T0 = 1e100` °C 는 첫 스텝 전의 `Q_rad_rs` 이고, `epsilon_hs = 1e-300` 또는 0 에 `E_heater = 1e84` W 처럼 표면이 6.41e80 K 에 이르는 스텝은 그 스텝의 `Q_rad_hs` 를 inf 인 값처럼 밝힙니다(예전에는 "inputs are beyond what float64 can represent" 만 알렸습니다). 계수는 유한해도 수지의 항은 넘칠 수 있어, 표면 수지를 계산할 때마다(구간 양 끝, 구간을 넓힐 때, Brent 법의 모든 점) 저장 항 `C·V/dt · T_hb`, 전도 항 `A·K_cond · T_hs`, 이 둘과 `E_heater` 의 합, 몸체 온도, 전도 열, 대류 열, 순복사, 잔차를 확인합니다. 처음 유한하지 않은 항이 나오면 스텝, 시험한 표면온도와 그것이 어느 계산이었는지, 항의 이름·인수·입력을 담은 `ValueError` 를 내므로 Brent 법은 NaN 을 받지 않습니다(`dt = 1e-302` s 는 `C·V/dt = 1.56e306` W/K 에 293.15 K, `k = 1e303` W/mK 는 `A·K_cond = 6.4e305` W/K 에 294.15 K 를 곱해 넘치고, `W = 1e306` m·`k = c = 1e-5`·`T_init = T_mr = 100` °C 는 구간 위 끝 374.15 K 의 대류 열이 넘칩니다. 예전에는 모두 Brent 법의 "function value ... is NaN" 만 알렸습니다). 각 스텝 뒤 정상 표면 판정의 수지도 같이 확인합니다. 시각 `(k + 1) * dt` 가 float64 를 넘치는 `dt`(`dt = 1e308` 은 `time = inf` 의 성공이었습니다)는 그 스텝을 계산하기 전에 `ValueError` 입니다. 한 스텝이 저장하는 값(온도, 에너지·엔트로피·엑서지 항, 총 복사 포함)이 모두 유한해야 그 표본을 이력에 넣고, 아니면 스텝, 값의 이름과 식, 그 스텝 끝의 온도를 밝힌 `ValueError` 이며 그 스텝의 표본은 어느 이력에도 들어가지 않습니다(`c = 1e304`, `D = 1` m, `dt = 1e307` s 는 `C·V` 에 온도 변화를 먼저 곱해 `Q_st` 가 inf 였지만 저장 전력은 346.42 W 이고, `W = 2e306` m·`E_heater = 2e306` W·`T_mr = 20` °C·`k = 1e-4` W/mK·`c = 0.01` J/kgK·`dt = 3600` s 는 총 복사 `Q_rad_hs` 가 inf 입니다. 나머지 입력을 기본값으로 두면 `C·V/dt` 가 먼저 넘칩니다. 둘 다 예전에는 이력에 무한대를 담은 성공이었고, 둘째는 `X_eff = nan` 이었습니다). 계산을 마치기 전에 `X_eff` 도 유한해야 합니다. 그래서 표본은 시각까지 스텝이 끝난 뒤 모든 이력에 함께 들어가고, 이력의 길이는 언제나 같습니다. 계산을 시작할 때 이전 계산의 결과(이력, 스텝 값, `X_eff`, 수지 딕셔너리, 유도량)를 모두 지우므로, 실패한 계산에는 이전 계산의 결과도 `X_eff`·수지도 없습니다(예전에는 두 번째 계산이 실패하면 빈 이력 옆에 첫 계산의 `X_eff` 가 남았습니다). 남는 것은 그 계산의 것입니다: 끝난 스텝까지의 이력, 마지막으로 끝난 스텝의 스텝 값과 온도 `T_hb`·`T_hs`·`T_hb_old`·`T_hb_next`(끝난 스텝이 없으면 스텝 값은 없고 `T_hb = T_hs = T_init` 의 K 값), 유도량. 그 가운데 둘은 마지막으로 끝난 스텝의 값이 아닙니다. `h_cp` 는 시도한 스텝의 계수이고(`W = 2.18e305` m, `T0 = −270` °C, `T_mr = T_a_room = T_init = 34` °C, `E_heater = 6e306` W, `c = 0.0437`, `k = 1.06e-3`, `dt = 1` s 에서 다섯째 스텝은 1.8106 W/m²K, 넷째 스텝은 1.7554 W/m²K), 계산 전에 한 번 구하는 방 표면 복사 `Q_rad_rs`·`S_rad_rs` 는 구한 값 그대로입니다(2e306 m 판은 `Q_rad_rs = inf`). 열수지는 매 스텝과 정상 판정 모두 방 표면과의 순복사 `A·ε_hs·ε_rs·σ·(T_mr⁴ − T_hs⁴)` 를 `(T_mr − T_hs)(T_mr + T_hs)(T_mr² + T_hs²)` 꼴로 계산하므로, 온도와 `Q_st`·`Q_cond`·`Q_conv` 는 엑서지 기준온도 `T0` 와 무관합니다(보고하는 총 복사 `Q_rad_rs`·`Q_rad_hs` 와 엔트로피·엑서지 항만 `T0` 에 따릅니다). 예전처럼 `T0` 기준 총 복사 두 항의 차로 풀면 `T0 = 1e6` °C 에서 각 항이 약 9e16 W(float64 간격 16 W)라 다른 수지를 풀었고(표면 344.381 K 대신 344.137 K), 정상 판정이 정확히 0 으로 지워진 채 5.73 W 가 빠졌습니다. 정상상태는 전력으로 판정합니다. 허용치는 `E_heater` 의 비율이라 그 크기가 `dt` 와 무관하고(예전 허용치는 `dt` 에 따라 줄거나 커졌습니다), 스텝의 전력 자체는 `dt` 에 따라 다릅니다(첫 스텝 저장 전력은 `dt = 1` s 에서 954.90 W, 10 s 에서 949.88 W). 한 스텝이 끝났을 때 다음 세 조건을 모두 만족하면 계산을 마칩니다: `|Q_st| ≤ 1e-6 · E_heater`, 몸체 에너지 수지 `|E_heater − Q_st − Q_cond| ≤ 1e-7 · E_heater`, 그 스텝의 표면온도에서 대류계수를 다시 계산한 정상 표면 수지 `|E_heater − A·h(T_hs)·(T_hs − T_a_room) − A·ε_hs·ε_rs·σ·(T_hs⁴ − T_mr⁴)| ≤ 1e-6 · E_heater`(순복사는 위의 인수분해 꼴, 정확한 산술에서는 `Q_rad_rs − Q_rad_hs`). 각 스텝은 이전 표면온도의 대류계수로 풀고(`h_cp` 는 마지막 스텝이 쓴 값), 한 스텝 끝의 `h(T_hs)` 는 다음 스텝이 쓰는 계수입니다. 그래서 셋째 조건이 더하는 상관식 호출은 계산 한 번에 하나, 어느 스텝도 쓰지 않는 마지막 스텝 뒤의 계수뿐입니다(기본값 950 스텝에 951 번; 셋째 조건이 없던 계산은 950 번). TMHP 상관식은 Rayleigh 수 1e9 에서 4.7 % 떨어지므로(기본값에서 표면 315.4739649 K, 3.502 → 3.338 W/m²K, bet-lab/TMHP#343) 다시 계산한 계수가 필요합니다: `E_heater = 398.244777` W 에서는 경계를 넘은 스텝이 이전 계수로 수지를 맞춰 예전 판정을 모두 통과했고, 1196 스텝 만에 정상상태보다 0.319 K 낮은 채 끝나 돌려준 온도에서 입력의 5.86 W(1.47 %)가 표면 손실에서 빠졌습니다. 열용량이 작은 얇은 판(`c = 50`, `D = 0.5` mm)도 긴 `dt` 에서 저장 전력이 작은 채 표면이 움직이는데, 저장 전력만으로는 3~4 스텝 만에 정상상태에서 0.35~1.7 mK 어긋난 채 끝났습니다. 같은 불연속 때문에 정상 표면 손실이 표면온도에 단조롭지 않아, 기본 히터는 입력 약 392.38–398.244 W 에서 경계 양쪽에 약 0.3 K 떨어진 정상상태가 둘이고, 계산은 `T_init` 에서 닿는 쪽을 돌려줍니다(395 W 에서 20 °C 시작은 표면 315.2968 K, 80 °C 시작은 315.6164 K). 정상상태 보장은 잔차 기준입니다: 세 잔차가 허용치 안이라는 것이지, 돌려준 온도가 그 입력의 정상상태라는 뜻은 아닙니다. 불연속 근처에서 두 근 구간 밖으로 잔차 허용치(`1e-6 · E_heater`, 400 W 에서 약 0.4 mW) 정도 벗어난 입력은 정상상태가 없는 가지에서 멈출 수 있고, 그때 몸체는 하나뿐인 정상온도에서 최대 약 0.3 K 떨어집니다: 20 °C 에서 시작한 398.24443 W 는 아래 가지 꼭대기의 손실 398.244380742 W 보다 49 µW 크지만 아래 가지에서 0.319 K 낮게 멈추고, 80 °C 에서 시작한 392.38013 W 는 위 가지 바닥의 손실 392.380184459 W 보다 54 µW 작지만 위 가지에서 0.320 K 높게 멈춥니다. 다른 경계(240 K 복사벽, 표면 276.6965 K)에서는 147.667744 W 와 143.580074 W 가 0.285 K, 0.281 K 떨어집니다. 이는 상관식의 불연속(bet-lab/TMHP#343)에서 오며, 그 이슈가 해결되면 다시 봅니다. 예전의 스텝당 온도 변화율 1e-8 기준은 `dt = 1e-5` s 에서 1000 W 중 955 W 가 저장 중인데도 한 스텝 만에 끝났고, 예전 수지 허용치(`1000·eps` 곱하기 항 크기)는 `C·V/dt` 에 비례해 `dt = 1e-13` s 에서 20.3 MW 가 되어, 몸체 온도가 움직이지 않은 채 955 W 가 빠진 상태를 2 스텝 만에 받아들였습니다. 정상상태에 이르는 스텝 수는 `dt` 에 따라 달라집니다: 10000 스텝 안에 세 조건을 만족하지 못하면 세 잔차를 담은 `RuntimeError` 입니다(기본 히터는 `dt = 0.5` s 에서 이미 그렇고(`C·V/dt` 가 넘칠 만큼 짧은 `dt = 5e-324` s 는 유도량의 `ValueError` 입니다), `dt = 1e-13` s 처럼 float64 가 몸체 온도를 움직이지 못하는 스텝도 몸체 수지가 매 스텝 955 W 어긋난 채 여기에 이릅니다). 몸체 온도의 float64 간격 하나가 몸체 수지를 허용치보다 크게 움직이는데(`(C·V/dt + A·K_cond)·ulp(T_hb)`) 수지가 닫히지 않으면, 메시지가 마지막 몸체 온도에서의 그 민감도와, 같은 간격에서 `dt` 가 길수록 줄어드는 저장 몫 `C·V/dt·ulp(T_hb)`, `dt` 와 무관한 전도 몫 `A·K_cond·ulp(T_hb)`(기본 몸체 256–512 K 에서 1.8e-9 W)를 알려 주고, 전도 몫이 그 온도에서 허용치보다 작은지, 같거나 큰지를 말합니다. float64 간격은 몸체 온도가 2의 거듭제곱(256 K 등)을 지날 때 절반이나 두 배가 되므로 이 말은 그 온도에서만 맞고, 메시지는 그 구간 밖을 "적어도 두 배"(위)·"많아야 절반"(아래)으로만 말합니다: 12 mW 에서 255.999 K 에 머문 몸체는 전도 몫이 허용치의 0.76 배이지만 3600 s 계산은 289.6 K 에 자리 잡아 1.52 배가 되고, 256.001 K 에 머문 몸체는 1.52 배이지만 −40 °C 방에서 3600 s 계산은 233.2 K 에 자리 잡아 0.76 배로 풀립니다. 이는 진단값이지 판정이 아니고, 이 근처의 수렴은 `dt` 구간이 아니라 스텝 값마다 갈립니다: 기본 몸체에서 1e-5 s–1e12 s 의 스텝 16개를 시험했을 때, 3 mW(전도 몫이 허용치 3e-10 W 의 6배)는 `dt` = 3, 10, 30, 100, 3600 s 에서만 풀렸고(1, 3.5, 7, 777, 3500, 1e5 s 와 나머지에서는 풀리지 않음), 10 mW 는 그 가운데 3 s–1e12 s 의 12개 중 1e8 s 를 뺀 11개에서 풀렸으며(1e8 s 는 수지가 총 복사 항의 차를 쓰던 때 14 스텝에 풀렸습니다: 거기서 닫히는지는 반올림 하나에 달렸습니다), 1 mW 는 16개 어디서도 풀리지 않았습니다. 대류계수는 공기 물성 범위가 정해진 TMHP 수직판 상관식에서 옵니다. 그 안에서 실패하거나 계수가 유한한 0 이상의 값이 아니면 스텝 번호, 표면·실내 공기·몸체 온도, 판 높이 `H`, `dt` 를 담은 `ValueError` 입니다. 초기 상태에서 실패하면 스텝 번호는 0 이고, 메시지는 초기 상태라고 밝히며 `T_init` 을 °C 와 K 로 주고, 아직 시간 스텝이 관여하지 않는다고 말합니다(`T_init = 1e6` °C; 보통 온도의 `H = 1e150` m). 스텝을 마친 뒤 실패하면 더 짧은 `dt` 를 권합니다: `epsilon_hs = 0` 이면 표면이 실내 공기 온도에서 시작해 첫 스텝의 지연 계수가 0 이고 표면에서 나가는 열이 없어, 86400 s 한 스텝이 얇은 판(`c = 50` J/kgK, `D = 0.5` mm)을 5.5e5 K 로 올렸고 TMHP 의 복소수 Nusselt 수가 `TypeError` 로 새어 나왔습니다. 더 짧은 `dt` 가 각 스텝을 이전 표면온도 가까이에 둡니다(같은 판이 3600 s 에서는 풀립니다). 기본 판은 `epsilon_hs = 0` 에서 86400 s 한 스텝 뒤 5832 K 에 이르지만 10 스텝 만에 411.98 K 로 풀립니다. 기본값은 950 스텝에 344.412 K 입니다.

#### 출력 속성

**시간 이력 (리스트):**
- `time` (list): 각 스텝이 끝나는 시각 `(k + 1) · dt` [s]. 이력의 `k` 번째 값은 그 시각의 상태와 그 스텝(후진 오일러)의 흐름이고, 초기 상태(`T_init`, 시각 0)는 이력에 없습니다.
- `T_hb_list` (list): 히터 본체 온도 이력 [K]
- `T_hs_list` (list): 히터 표면 온도 이력 [K]

**에너지 이력:**
- `E_heater_list` (list): 입력 전력 이력 [W]
- `Q_st_list` (list): 축열 열전달률 이력 [W]
- `Q_cond_list` (list): 전도 열전달률 이력 [W]
- `Q_conv_list` (list): 대류 열전달률 이력 [W]
- `Q_rad_hs_list` (list): 히터 표면 복사 열전달률 이력 [W]
- `Q_rad_rs_list` (list): 방 표면 복사 열전달률 이력 [W]

**엔트로피/엑서지 이력:**
- `S_*_list`: 각 엔트로피 항목의 시간 이력
- `X_*_list`: 각 엑서지 항목의 시간 이력

**최종 값:**
- `X_eff` (float): 전기 1 W 당 바깥으로 나가는 총(gross) 엑서지 `(X_rad_hs + X_conv) / E_heater` [-]. `X_rad_hs` 는 표면이 내보내는 복사 전체이므로 방 표면에서 받아 다시 내보내는 복사(`X_rad_rs`)도 들어 있습니다. 그래서 전력이 작으면 1 을 넘을 수 있습니다(10 W, `T0 = -20` °C, 방 표면 20 °C 에서 2.414). 전기 1 W 당 순(net) 엑서지는 `(X_rad_hs + X_conv - X_rad_rs) / E_heater` 이고(같은 경우 0.138), 따로 속성으로 두지 않습니다. 어떤 비를 효율로 보고할지는 이슈 #17 에서 정합니다.

**밸런스:** 서브시스템별로 구성 (히터 본체, 히터 표면)

---

### `Fan`

팬의 성능 데이터를 저장하고 분석하는 클래스입니다.

#### 입력 파라미터

`__post_init__`에서 세 가지 팬 데이터가 자동으로 로드됩니다:
- `fan1`: 원심 팬 (유량, 압력, 효율 데이터)
- `fan2`: 원심 팬 (유량, 압력, 효율 데이터)
- `fan3`: 축류 팬 (유량, 전력 데이터)

#### 메서드

##### `get_efficiency(fan, dV_fan)`
주어진 유량에 대한 팬 효율을 계산합니다.

**입력:**
- `fan` (dict): 팬 데이터 딕셔너리
- `dV_fan` (float): 유량 [m³/s]

**출력:**
- `float`: 효율 [-]

##### `get_pressure(fan, dV_fan)`
주어진 유량에 대한 팬 압력을 계산합니다.

**입력:**
- `fan` (dict): 팬 데이터 딕셔너리
- `dV_fan` (float): 유량 [m³/s]

**출력:**
- `float`: 압력 [Pa]

##### `get_power(fan, dV_fan)`
주어진 유량에 대한 팬 소비 전력을 계산합니다.

**입력:**
- `fan` (dict): 팬 데이터 딕셔너리
- `dV_fan` (float): 유량 [m³/s]

**출력:**
- `float`: 전력 [W]

**수식:** 압력·효율 데이터가 있는 팬(`fan1`, `fan2`)은 카탈로그 유량 범위 안에서 3차 최소제곱 곡선으로
$$P = \frac{\Delta P \cdot \dot{V}}{\eta}$$
입니다. 카탈로그 최소 유량 $\dot{V}_{min}$ 보다 작은 유량에서는 그 점을 지나는 2차 시스템 곡선 위에서 팬이 느려진다고 보고(팬 상사 법칙, 효율 일정)
$$P = P(\dot{V}_{min}) \left(\frac{\dot{V}}{\dot{V}_{min}}\right)^3$$
입니다. `fan3` 은 압력·효율 대신 전력 데이터가 있어 전력을 유량의 4차 최소제곱 곡선으로 맞추고, 0 유량 바로 위에서 곡선이 조금 음수가 되므로 0 W 로 자릅니다(카탈로그 최소 유량이 0 이라 상사 구간이 없습니다). 유량 0 은 0 W, 음수·NaN·카탈로그 최대보다 큰 유량은 `ValueError` 입니다. `dV_fan` 은 실수 스칼라여야 하며 `bool`·문자열·복소수·배열·NumPy 기간은 `TypeError` 입니다(예전에는 `True` 가 1 m³/s 로 읽혀 271.53 W 였고, `timedelta64(1, "ns")` 도 271.53 W 였습니다). `monotone_breakpoints` 의 `slope` 가 NaN 이나 무한대이면 `slope` 를 이름으로 담은 `ValueError` 입니다(예전에는 선형대수 안에서 `LinAlgError`). 음의 유한 `slope`(냉방)는 그대로 쓸 수 있습니다. 다만 근 찾기에서 float64 로 다룰 수 없을 만큼 큰 유한 `slope`(`fan3` 에서 ±1.7e308)도 `slope` 를 담은 `ValueError` 입니다.

##### `show_graph()`
유량 대비 압력 및 효율 그래프를 출력합니다.

---

### `Pump`

펌프의 성능 데이터를 저장하고 분석하는 클래스입니다.

#### 입력 파라미터

`__post_init__`에서 두 가지 펌프 데이터가 자동으로 로드됩니다:
- `pump1`: 펌프 1 (유량, 효율 데이터)
- `pump2`: 펌프 2 (유량, 효율 데이터)

#### 메서드

##### `get_efficiency(pump, dV_pmp)`
주어진 유량에 대한 펌프 효율을 계산합니다.

**입력:**
- `pump` (dict): 펌프 데이터 딕셔너리
- `dV_pmp` (float): 유량 [m³/s]

**출력:**
- `float`: 효율 [-]

##### `get_power(pump, V_pmp, dP_pmp)`
주어진 유량과 압력 차이에 대한 펌프 소비 전력을 계산합니다.

**입력:**
- `pump` (dict): 펌프 데이터 딕셔너리
- `V_pmp` (float): 유량 [m³/s]
- `dP_pmp` (float): 압력 차이 [Pa]

두 입력은 먼저 Python `float` 로 바뀝니다(NumPy `float16` 등 실수는 같은 값의 Python float 와 같은 결과이고, `bool`·`None`·문자열·복소수·배열·NumPy 기간은 `TypeError`). 예전에는 `np.float16(0.001)` 유량이 효율 다항식을 float16 으로 계산해 NaN 이 되어 `ValueError` 였습니다. 압력 상승은 유한한 0 이상이어야 하고, 유량 0 의 지름길보다 먼저 검사합니다(예전에는 `get_power(pump1, 0.001, inf)` 가 inf, 유량 0 에서는 inf·NaN 압력에도 0 W 였습니다). 압력 상승 0 은 0 W 입니다. 유량은 0 이거나 카탈로그 범위 안의 유한한 값이어야 합니다.

스칼라와 배열을 모두 받는 `Pump.get_efficiency`, `Fan.get_efficiency`, `Fan.get_pressure` 는 한 규칙을 씁니다: 스칼라는 위와 같고, NumPy 배열은 float64 로 넓히기 전에 dtype 이 정수·실수인지 확인하며(`array([True])`·`array([0.001+2j])`·문자열 배열·object 배열·기간 배열은 `TypeError`), 리스트·튜플은 실수 스칼라나 그런 리스트·튜플만 담을 수 있고 원소마다 스칼라 규칙을 적용합니다(기간 원소, 리스트·튜플 안의 배열, 모양이 고르지 않은 중첩은 `TypeError`; 예전에는 `[np.array([1], dtype="timedelta64[ns]")]` 가 object 배열로 바뀌며 틱 수 1 이 되어 1 m³/s 의 압력을 돌려주었습니다). NaN·무한대 유량은 카탈로그 범위 밖으로 `ValueError` 입니다.

**출력:**
- `float`: 전력 [W]

**수식:**
$$P = \frac{\Delta P \cdot \dot{V}}{\eta}$$

##### `show_graph()`
유량 대비 효율 그래프를 출력합니다.

---

## 동적 시스템 모델

### `ElectricBoiler_Dynamic`

전기 보일러의 동적 시뮬레이션을 수행합니다. 시간에 따른 시스템 상태 변화를 계산합니다.

#### 입력 파라미터

**시간 파라미터:**
- `dt` (float, 기본값: 60): 시간 간격 [s]
- `Sim_time` (float, 기본값: 86400): 시뮬레이션 시간 [s] (24시간)

**기타 파라미터:** `ElectricBoiler`와 동일

#### 출력 속성

**시간 배열:**
- `time` (numpy.ndarray): 시간 배열 [s]

**기타:** `ElectricBoiler`와 유사하지만, 시간에 따른 변화를 고려합니다.

---

## 보조 함수

### COP 계산 함수

#### `calculate_ASHP_cooling_COP(T_a_int_out, T_a_ext_in, Q_r_int, Q_r_max, COP_ref)`

공기원 히트펌프 냉방 모드의 COP를 계산합니다.

**입력:**
- `T_a_int_out` (float): 실내 공기 온도 [K]
- `T_a_ext_in` (float): 외부 공기 온도 [K]
- `Q_r_int` (float): 실내 열부하 [W]
- `Q_r_max` (float): 최대 냉방 용량 [W]
- `COP_ref` (float): 기준 COP [-]

**출력:**
- `float`: 계산된 COP [-]

**수식:**
$$\text{PLR} = \frac{Q_{r,int}}{Q_{r,max}}$$

$$\text{EIR}_{T} = 0.38 + 0.02 \cdot T_{a,int,out} + 0.01 \cdot T_{a,ext,in}$$

$$\text{EIR}_{PLR} = 0.22 + 0.50 \cdot \text{PLR} + 0.26 \cdot \text{PLR}^2$$

$$\text{COP} = \frac{\text{PLR} \cdot \text{COP}_{ref}}{\text{EIR}_{T} \cdot \text{EIR}_{PLR}}$$

**참고:** [IBPSA 논문](https://publications.ibpsa.org/proceedings/bs/2023/papers/bs2023_1118.pdf)

---

#### `calculate_ASHP_heating_COP(T0, Q_r_int, Q_r_max)`

공기원 히트펌프 난방 모드의 COP를 계산합니다.

**입력:**
- `T0` (float): 환경 온도 [K]
- `Q_r_int` (float): 실내 열부하 [W]
- `Q_r_max` (float): 최대 난방 용량 [W]

**출력:**
- `float`: 계산된 COP [-]

**수식:**
$$\text{PLR} = \frac{Q_{r,int}}{Q_{r,max}}$$

$$\text{COP} = -7.46 \cdot (\text{PLR} - 0.0047 \cdot T_0 - 0.477)^2 + 0.0941 \cdot T_0 + 4.34$$

**참고:** [MDPI 논문](https://www.mdpi.com/2071-1050/15/3/1880)

---

#### `calculate_GSHP_COP(Tg, T_cond, T_evap, theta_hat)`

지열 히트펌프의 수정된 카르노 기반 COP를 계산합니다.

**입력:**
- `Tg` (float): 지반 온도 [K]
- `T_cond` (float): 응축기 냉매 온도 [K]
- `T_evap` (float): 증발기 냉매 온도 [K]
- `theta_hat` (float): 무차원 평균 유체 온도 [-]

**출력:**
- `float`: 계산된 COP [-]

**수식:**
$$\Delta T = T_g - T_{evap}$$

$$\text{COP} = \frac{1}{1 - \frac{T_g}{T_{cond}} + \frac{\Delta T \cdot \hat{\theta}}{T_{cond}}}$$

**참고:** [ScienceDirect 논문](https://www.sciencedirect.com/science/article/pii/S0360544219304347)

---

### 지열 시스템 함수

#### `G_FLS(t, ks, as_, rb, H)`

지열 보어홀의 g-function을 계산합니다. 이 함수는 시간 의존 열저항을 계산하는 데 사용됩니다.

**입력:**
- `t` (float): 시간 [s]
- `ks` (float): 지반 열전도율 [W/mK]
- `as_` (float): 지반 열확산율 [m²/s]
- `rb` (float): 보어홀 반경 [m]
- `H` (float): 보어홀 높이 [m]

**출력:**
- `float`: g-function 값 [mK/W]

**참고:** 이 함수는 캐싱을 사용하여 계산 속도를 향상시킵니다.

---

### 열전달 함수

#### `calc_h_vertical_plate(T_s, T_inf, L)`

수직 평판의 자연 대류 열전달 계수를 계산합니다.

**입력:**
- `T_s` (float): 표면 온도 [K]
- `T_inf` (float): 유체 온도 [K]
- `L` (float): 특성 길이 [m]

**출력:**
- `float`: 열전달 계수 [W/m²K]

**수식:**

Rayleigh 수:
$$\text{Ra}_L = \frac{g \beta \Delta T L^3}{\nu^2} \text{Pr}$$

Nusselt 수 (Churchill & Chu):
$$\text{Nu}_L = \left(0.825 + \frac{0.387 \text{Ra}_L^{1/6}}{[1 + (0.492/\text{Pr})^{9/16}]^{8/27}}\right)^2$$

열전달 계수:
$$h = \frac{\text{Nu}_L \cdot k_{air}}{L}$$

**참고:** [Churchill & Chu (1975)](https://doi.org/10.1016/0017-9310(75)90243-4)

---

### 밸런스 출력 함수

#### `print_balance(balance, decimal=2)`

모듈: `enex_analysis.enex_functions` (패키지 루트에서 내보내지 않는다).

```python
from enex_analysis.enex_functions import print_balance
```

에너지, 엔트로피, 또는 엑서지 밸런스를 출력합니다.

**입력:**
- `balance` (dict): 밸런스 딕셔너리
- `decimal` (int, 기본값: 2): 소수점 자릿수

**출력:**
- 없음 (콘솔에 출력)

**예시 출력:**
```
HOT WATER TANK EXERGY BALANCE: =====================

IN ENTRIES:
E_heater: 5234.56 [W]
X_w_sup_tank: 123.45 [W]

OUT ENTRIES:
X_w_tank: 4567.89 [W]
X_l_tank: 234.56 [W]

CONSUMED ENTRIES:
X_c_tank: 555.56 [W]
```

---

## 상수

### 물리 상수

다음 상수들이 `enex_engine.py`에 정의되어 있습니다:

- `c_a = 1005`: 공기 비열 [J/kgK]
- `rho_a = 1.225`: 공기 밀도 [kg/m³]
- `k_a = 0.0257`: 공기 열전도율 [W/mK]
- `c_w = 4186`: 물 비열 [J/kgK]
- `rho_w = 1000`: 물 밀도 [kg/m³]
- `mu_w = 0.001`: 물 동점성계수 [Pa·s]
- `k_w = 0.606`: 물 열전도율 [W/mK]
- `sigma = 5.67e-8`: Stefan-Boltzmann 상수 [W/m²K⁴]

### 엔트로피 계수

- `k_D = 0.000462`: 직달 일사 엔트로피 계수 [-]
- `k_d = 0.0014`: 확산 일사 엔트로피 계수 [-]

### 연료 특성

- `ex_eff_NG = 0.93`: 천연가스 엑서지 효율 [-] (Shukuya 2013)

---

## 사용 시 주의사항

1. **온도 단위**: 모든 온도 입력은 섭씨 [°C]로 입력하되, 내부적으로 켈빈 [K]로 변환됩니다.

2. **유량 단위**: 유량은 [L/min]로 입력하되, 내부적으로 [m³/s]로 변환됩니다.

3. **시스템 업데이트**: 모든 컴포넌트 클래스는 `system_update()` 메서드를 호출한 후에만 결과를 사용할 수 있습니다.

4. **반복 계산**: 일부 시스템(예: 지열 히트펌프)은 반복 수치해법을 사용하므로, 수렴 조건을 확인하세요.

5. **밸런스 딕셔너리**: 밸런스 딕셔너리는 `system_update()` 호출 후에 생성됩니다.

6. **동적 모델**: `ElectricHeater`와 같은 동적 모델은 시간 이력을 리스트로 저장하므로, 메모리 사용량에 주의하세요.


## 신재생 에너지 시스템 및 열저장 모델

### `PV_to_Converter`

태양광 패널(PV Cell), 충전 컨트롤러, 배터리, DC/AC 인버터로 이어지는 전체 시스템의 에너지, 엔트로피, 엑서지 밸런스를 계산합니다.

#### 입력 파라미터 (단위: K 및 무차원)
- `A_pv`, `alp_pv`, `eta_pv`: PV 패널 면적, 흡수율, 효율
- `I_DN`, `I_dH`: 직달 및 확산 일사량 [W/m²]
- `eta_ctrl`, `eta_batt`, `eta_DC_AC`: 각 전력 변환기기의 효율
- `T_ctrl`, `T_batt`, `T_DC_AC`: 각 기기의 운전 온도 [K]

#### 메서드
- `system_update()`: 제공된 일사량과 온도를 기반으로 밸런스 속성들을 업데이트

#### 출력 속성
- `E_pv0`, `E_pv1`, `E_pv2`, `E_pv3`: 각 단계별 생산/전달된 에너지 [W]
- 각 컴포넌트별 소멸된 엑서지(`X_c_pv`, `X_c_ctrl`, `X_c_batt`, `X_c_DC_AC`)

---

### `StratifiedTankTDMA`

1차원 열성층화(Thermal Stratification) 온수 탱크 모델로, TDMA (Tri-Diagonal Matrix Algorithm)를 활용하여 노드별 온도를 계산합니다. 부력에 의한 자연 대류를 유효 열전도율(Effective Thermal Conductivity)로 반영합니다.

#### 입력 파라미터
- `H`, `N`, `r0`: 탱크 높이, 층(노드) 개수, 내부 반경
- `x_shell`, `x_ins`, `k_shell`, `k_ins`: 탱크 벽면 및 단열 두께/열전도율
- `h_w`, `h_o`, `C_d_mix`: 내/외부 열전달 계수 및 혼합 계수

#### 주요 메서드
- `update_tank_temp(T, dt, T_in, dV_use, T_amb, T0, ...)`: 시간 간격 `dt` 동안 탱크 온도 프로파일(numpy 배열 `T`)을 업데이트
- `effective_conductivity(T_upper, T_lower)`: 역전층 발생 시 혼합 효과를 모사하기 위한 유효 열전도율 계산
- `info(as_dict, precision)`: 탱크 설정 및 현재 상태 반환

---
