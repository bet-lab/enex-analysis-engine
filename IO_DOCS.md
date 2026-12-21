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

`enex_analysis.electric_boiler.ElectricBoiler` — 전기 히터가 완전혼합 저탕조를 데우고 3방 혼합 밸브가 상수(mains) 우회수와 섞어 급탕하는 모델입니다. 동적 해석은 아래 [동적 저장 탱크 모델](#동적-저장-탱크-모델)의 공용 엔진을 씁니다.

#### 생성자 (키워드 전용)

- `heater_capacity` [W], `V_tank_full` [m³], `T_sup_w_C` (밸브 우회 상수 온도) [°C], `T_tank_w_lower_bound_C`·`T_tank_w_upper_bound_C` (온도조절기 하한·상한) [°C], `T_tank_w_in_C` (보충수 입구) [°C], `T_mix_w_out_C` (급탕 목표) [°C], `dV_mix_w_out_max` (사용 비율 1일 때 급탕 유량) [m³/s] — 필수.
- `UA_tank` [W/K] (기본 0), `on_schedule` (`{"winter": [(시작_h, 끝_h), …]}`, 기본 하루 종일). 운전 창이 스텝 중간에 열리거나 닫히면 그 시각에서 스텝을 나누므로, 히터는 창 안의 구간에서만 켜질 수 있습니다(아래 [부분 구간](#스텝-안의-부분-구간)).
- 벽 열용량: `C_tank_empty` [J/K] 는 수위에 비례하지 않는 벽 열용량입니다. `M_tank_empty` [kg] 는 `c_tank_wall` [J/(kg·K)] 와 함께 줄 때만 열용량(`M·c`)으로 더해지며, 물의 비열을 곱하지 않습니다. `c_tank_wall` 없이 `M_tank_empty` 만 주면 `ValueError` 입니다.
- 보충 정책: `tank_always_full` (기본 `True`), `prevent_simultaneous_flow` (기본 **`False`**), `dV_tank_w_in_refill` [m³/s], `tank_level_lower_bound`·`tank_level_upper_bound` (기본 0.2·0.8), `tank_level_min` (기본 0.05). 지연 보충 모드(`prevent_simultaneous_flow=True` 또는 `tank_always_full=False`)에서는 양수 `dV_tank_w_in_refill` 이 없으면 생성 시 `ValueError` 입니다. `tank_always_full=False` 에서 `tank_level_lower_bound` 가 `tank_level_min` 보다 낮아도 `ValueError` 입니다(유출이 `tank_level_min` 에서 멈춰 보충이 시작되지 않으므로).
- `subsystems` — `{이름: 서브시스템}` (예: TMHP `UVLamp`). 결합 계약은 아래 동적 절을 따릅니다. 집열기와 UV 램프는 종류마다 하나만 받습니다. 같은 종류를 둘 주면 결과 열 이름이 겹쳐 서로 덮이므로 생성 시 `ValueError` 입니다. 이름이 만드는 열(`Q_sub_<이름> [W]`, `E_sub_<이름> [W]`)이 공통 결과 열과 같아도(예: 이름 `tank` → `Q_sub_tank [W]`) 생성 시 `ValueError` 입니다. 공개 속성 `subsystems` 로 남으며, 실행마다 그 장치와 현재 정격을 읽어 같은 검사를 합니다.
- 구성요소 온도(`T_sup_w_C`, `T_tank_w_in_C`, `T_mix_w_out_C`, 온도조절기 하한·상한)는 유한하고 0 K 초과여야 하며, 하한이 상한보다 높으면 안 됩니다. 밸브가 섞을 수 있으면(우회 상수 `T_sup_w_C` 가 급탕 목표 `T_mix_w_out_C` 보다 낮으면) 보충수 `T_tank_w_in_C` 는 우회 상수보다 차가우면 안 됩니다. 더 차가운 보충수는 스텝 수지에 끝 온도를 여럿 허용하므로(아래 [3방 혼합 밸브](#3방-혼합-밸브)), 두 온도와 그 이유를 담은 `ValueError` 입니다. 우회 상수가 목표 이상이면 밸브가 섞지 않으므로 보충수 온도를 묻지 않습니다. 생성 시와 `analyze_steady`·`analyze_dynamic` 호출마다 설정 전체를 다시 검사하므로(`validate_configuration`), 생성 뒤 속성을 바꿔도 `ValueError` 로 걸립니다. 검사 대상은 탱크 제원, 보충 방식, 구성요소 온도, 급탕 유량 `dV_mix_w_out_max`, 히터 출력 `heater_capacity` 이고, `GasBoilerTank` 은 `T_exh`·보충수 입구 `T_tank_w_in_K`·`eta_comb`·`burner_capacity`, `EB_PV_ESS` 는 `T_inv_K`·인버터 효율·초기 충전 상태도 같은 검사를 받습니다. 장치 설정도 실행마다 공개 속성에서 새로 읽고 그때 검사합니다. 실행 사이에 모델이 따로 간직하는 장치 설정은 없습니다(집열기·PV 배열·배터리의 계산용 사본도 실행마다 그때의 공개 속성에서 새로 만듭니다). `subsystems`, `stc`·`uv`·`stc_mode`·`stc_schedule`(`SolarAssistedGasBoiler` 는 `preheat_schedule`)·`site`·`start_time`, `pv`·`ess`·`eta_inv`·`T_inv_K`, 집열기 정격 `dV_stc_w`(양수·유한)·`E_stc_pump`(유한·0 이상), UV 램프의 출력·노출 시간·점등 횟수·`heat_to_water_fraction`(0 이상 1 이하), 운전 창(히터·버너 `on_schedule`, 집열기 `stc_schedule`·`preheat_schedule`)이 그렇습니다. 점등 횟수 `num_switching` 은 정수로 바꾸기 전에 1 이상의 정수인지 보므로 0, −1, 1.9, 무한대는 `ValueError` 입니다(TMHP 생성자와 같은 계약입니다. 램프를 끄려면 붙이지 않습니다). 운전 창은 `analyze_steady` 도 거치는 공통 검사에서 보므로, 시각이 NaN 인 창은 정상·동적 호출 모두 그 설정 이름을 담은 `ValueError` 입니다. 그래서 장치를 바꿔 끼우거나 정격을 바꾸면 다음 실행부터 그 값을 쓰고, 잘못된 값이면 그 속성 이름을 담은 `ValueError`(장치 종류가 틀리면 `TypeError`)입니다. 켈빈 값(`T_sup_w_K` 등)은 섭씨 속성에서 그때그때 계산하므로, 섭씨 속성을 바꾸면 다음 호출부터 그 값을 씁니다. `analyze_steady` 는 인자 `T_tank_w`·`T0` 도 유한하고 0 K 초과여야 하고 `Q_heat_target` 은 유한해야 합니다. 온도와 정격(히터·버너 출력, 연소 효율, PV·배터리 값, `eta_inv`)은 범위를 보기 전에 실수인지 봅니다. 섭씨로 주는 온도(`T_sup_w_C`·`T_exh` 등, `analyze_steady` 의 `T_tank_w`·`T0`, `analyze_dynamic` 의 `T_tank_w_init_C`)는 켈빈으로 바꾸기 전에 봅니다(`True + 273.15` 가 274.15 K 로 통과하지 않게). `bool`, 문자열, `None`, 복소수는 그 이름과 `must be a real number` 를 담은 `ValueError` 입니다(문자열 `'0.9'` 가 변환 뒤 범위 검사를 지나 동적 실행에서 이름 없는 `TypeError` 로 멈추던 일을 막음). `int`·`float` 와 NumPy 정수·실수는 됩니다.
- `C_tank` 속성은 가득 찬 탱크의 총 열용량 `C_wall + ρ c V_full` [J/K] 입니다.

#### `analyze_steady(T_tank_w, T0, Q_heat_target, return_dict=True)`

정격 출력 스냅숏입니다. `Q_heat_target > 0` 이면 히터가 정격 `heater_capacity` 로 켜지고(출력 변조 없음), 탱크 수지는 풀지 않으며 손실은 0 으로 보고합니다. 스냅숏에는 엑서지 열이 이미 들어 있습니다(dict 와 `return_dict=False` 의 한 행 DataFrame 모두, 열과 순서가 같음). 시작 상태가 없으므로 `Xst_tank = 0` 이고, 유량이 없으므로(NaN) 유량에 기대는 항(`Xc_tank`, `X_eff_sys` 등)은 NaN 입니다. 서브시스템이 하나라도 붙었거나(집열기·UV 램프·사용자 장치) PV 배선이 있는 모델(`EB_PV_ESS`)은 그 장치의 상태가 동적 해석에서만 생기므로 스냅숏에 엑서지 열을 넣지 않습니다(값을 지어내지 않음).

#### `analyze_dynamic(simulation_period_sec, dt_s, T_tank_w_init_C, dhw_usage_schedule, T0_schedule, I_DN_schedule=None, I_dH_schedule=None, T_sup_w_schedule=None, tank_level_init=1.0, result_save_csv_path=None)`

- `simulation_period_sec` 는 `dt_s` 로 나누어떨어져야 합니다(아니면 `ValueError`). 둘 다 어떤 계산보다 먼저 실수인지 보고(`bool`·문자열은 `ValueError`), 유한한 양수여야 합니다. 정수(`int`, NumPy 정수)는 Python `int` 로, 그 밖의 실수는 Python `float` 로 바꿔 나누어떨어짐·시간 격자·`time`·`dt` 에 그 값만 씁니다. 예전에는 `dt_s = np.float16(600)` 이면 `7201 % np.float16(600)` 이 0.0 이라 7,201 s 가 7,200 s 로 돌았고, 하루(86,400 s)는 float16 범위를 넘어 실패했습니다. 직화식 `GasBoiler` 도 같습니다.
- 모든 스케줄은 스텝마다 유한한 값 하나이며, 길이가 맞지 않거나 NaN·무한대가 있으면 `ValueError` 입니다. 일사(`I_DN`·`I_dH`)는 0 이상, 사점·상수 온도는 0 K 초과여야 합니다.
- `T_sup_w_schedule` [°C] 를 주면 그 스텝의 상수 온도가 밸브 우회수와 보충수 입구에 함께 쓰입니다(없으면 생성자의 `T_sup_w_C`·`T_tank_w_in_C`). 이때 보충수와 우회수가 같으므로 보충수 조건은 늘 맞습니다.
- 히터는 각 부분 구간의 시작 온도로 켜고 끄며, 구간 안에서 상한에 닿으면 꺼집니다. 보고하는 `E_heater` 는 구간 전력의 스텝 시간 평균입니다. 구간 안에서 꺼진 히터는 다음 구간(스텝)을 꺼진 상태로 시작합니다. 온도조절기 경계 비교에는 1e-9 K 허용오차를 둡니다.
- 엑서지 효율 `X_eff_sys = X_mix_w_out / X_tot` (정의는 바꾸지 않았습니다. `X_tot = E_heater + 서브시스템 구입 전력`).

#### 하이브리드

- `EB_STC_tank(*, stc, site, start_time, **kwargs)` — 집열기가 탱크 물을 순환(`tank_circuit`). 루프는 TMHP 집열기 제어기를 따릅니다(아래 [태양 시계와 집열기 보호](#태양-시계와-집열기-보호)).
- `EB_STC_preheat(*, stc, site, start_time, **kwargs)` — 집열기가 보충 상수를 예열(`mains_preheat`). TMHP `STCPreheat` 처럼 집열기는 상수 배관 안에 있습니다. 집열기 유량은 탱크 보충 유량 `dV_tank_w_in` 자체이고, 음해법 풀이가 시도하는 탱크 온도마다 그 온도의 보충 유량으로 출구 온도를 다시 구합니다. 상수 압력이 물을 밀므로 펌프가 없습니다. `E_stc_pump [W]` 는 0 이고, 집열기에서 `E_tot`·`X_tot` 로 들어가는 항은 없습니다. 집열기는 다음이 모두 맞을 때 그 구간에 들어갑니다(TMHP `_run_subsystems`). 운전 창이 열려 있고(이 모델은 `stc_schedule` 을 받지 않고 집열기의 `preheat_start_hour`–`preheat_end_hour` 를 TMHP `SolarThermalCollector.is_preheat_on` 처럼 읽습니다. 순서 있는 반열린 구간 `시작 ≤ 시각 < 끝` 이라 자정을 넘지 않고, 시작이 끝 이상인 쌍(18–06 시)은 열리지 않습니다(창 경계는 하나씩 가장 가까운 마이크로초로 반올림하고, 경계점은 float 비교로 스텝 시작보다 `BREAKPOINT_TOL_S` = 1 µs 넘게 뒤, 스텝 끝보다 1 µs 넘게 앞, 앞서 남긴 경계점보다 1 µs 넘게 뒤일 때만 스텝을 나누며, 조각마다 중점의 창 값을 씁니다. 곧 조각 중점을 초 단위로, 검사한 사본의 Python float 시각으로 만든 반올림 경계와 비교합니다. TMHP `is_preheat_on` 은 중점을 시 단위로, 장치에 담긴 시각 그대로와 비교합니다. 그래서 중점이 경계에 놓이거나 경계의 반올림 범위 안에 있으면 두 판정은 어느 쪽으로든 다를 수 있고, 장치의 시각이 정밀도가 낮은 NumPy 스칼라이면 더 넓게 다를 수 있습니다. 예를 들어 0.4 µs 에 열리는 창은 자정으로 반올림되어 0.6 µs 스텝을 켜지만 `is_preheat_on` 은 그 중점 0.3 µs 에서 꺼져 있습니다. 예는 아래 「스텝 안의 부분 구간」). 명시한 운전 창(아래 `schedule`·`stc_schedule`·`preheat_schedule`)은 다른 enex 일정처럼 시작이 끝보다 늦으면 자정을 넘는 창입니다. 다른 창은 `subsystems={"stc": SolarCollectorMainsPreheat(stc, schedule=[...])}` 처럼 어댑터의 `schedule` 로 주고, `GasBoilerTank` 은 `stc_schedule`, `SolarAssistedGasBoiler` 는 `preheat_schedule` 로 받습니다. 빈 목록은 집열기를 쓰지 않는다는 뜻입니다), 집열기 면 일사가 0 보다 크며, 동결 보호가 아니고, 구간 시작의 탱크 온도가 정하는 보충 유량(TMHP `_feed_flow` 와 같은 밸브 비율 × 급탕 요청, 용량 한계 포함)에서 계산한 출구가 상수보다 따뜻하고 `T_stc_tank_max` 보다 낮아야 합니다(이 유량이 0 이면 들어가지 않습니다). 들어간 구간에서는 `T_stc_w_in` = 상수, `T_stc_w_out` = `T_stc_pump_w_out` = 집열기 출구(펌프가 없으므로 같음)이고, 집열기를 지난 평균 유량 `dV_stc` 는 `stc_duty × dV_tank_w_in` 입니다. 운전 창이 스텝 일부만 덮으면 창 경계에서 스텝을 나눕니다. 창 안 구간의 보충수는 집열기를 지나고, 창 밖 구간의 보충수는 상수 온도로 들어가며, 스텝 행의 `T_tank_w_in` 은 두 구간의 보충 유량 가중 평균입니다(그래서 창 밖 구간에도 보충이 있었던 행은 `dV_stc` 가 `dV_tank_w_in` 보다 작습니다). 풀린 보충 유량에서 집열기 출구가 `T_stc_tank_max` 나 `T_stc_boil` 을 넘으면 그 구간의 나머지 동안 집열기를 우회합니다(TMHP `_preheat`). 이 배치의 `stc_duty [-]` 는 집열기가 배관에 든 비율 `min(경사(T_out, T_stc_tank_max), 경사(T_out, T_stc_boil))` 이고, 경사는 한계 위 0.05 K 에 걸쳐 1 에서 0 으로 줄며, 탱크 입구는 `T_mains + 비율 × max(0, T_out − T_mains)` 입니다. TMHP 가 `T_stc_tank_max < T_stc_boil` 을 요구하므로 끓음 경사는 저장 한계 경사보다 먼저 줄지 않습니다. 비율이 1 보다 작으면 `stc_limit_hold`(또는 `stc_boil_protected`)가 켜집니다. 이때 우회한 상수와 집열기 출구가 섞이는 엑서지 파괴는 `Xc_stc` 에 들어갑니다(펌프 항은 없습니다). 이 배치에는 루프 제어기도 펌프도 없으므로 `dT_stc_on`·`dT_stc_off`·`T_stc_lockout`·`E_stc_pump`·`dV_stc_w` 를 TMHP 기본값과 다르게 주면 그 이름을 담은 `ValueError` 입니다(설정이 조용히 무시되지 않게).
- 집열기 열 항목(`Q_sol_stc`, `Q_l_stc`, `E_stc_pump`, `dV_stc` 등)은 운전 비율 `stc_duty [-]`(탱크 루프에서는 펌프가 돈 시간 비율, 상수 예열에서는 집열기가 배관에 든 비율)를 곱한 구간 값의 스텝 시간 평균이고, 온도는 운전 중의 값(나뉜 스텝에서는 집열기 유량 가중 평균)입니다. 쉬는 집열기는 흡수 열 0 으로 보고합니다(정체한 집열기는 흡수한 만큼 잃습니다). `I_sol_stc [W/m2]` 는 집열기 면의 일사, `T_stc_stag [°C]` 는 쉬는 집열기의 정체 온도이고, 보호 작동은 `stc_freeze_protected`·`stc_limit_hold`·`stc_boil_protected`·`stc_stagnation_lockout` [-] 로 나옵니다. 집열기 값은 생성 시와 실행마다 검사합니다. 먼저 실수인지 보고(이름을 담은 `ValueError`), 모델의 site·start_time 에 놓은 사본을 다시 만들어 TMHP 가 범위를 봅니다(`A_stc must be a finite number > 0, got nan` 처럼). 탱크 루프에서 루프 유량 `dV_stc_w` 는 `None` 이거나 양수·유한, 펌프 전력 `E_stc_pump` 는 유한하고 0 이상이어야 합니다. 예전 집중 모델의 값(`A_stc_pipe`, `alpha_stc`, `h_o_stc`, `h_r_stc`, `k_ins_stc`, `x_air_stc`, `x_ins_stc`)은 생성 때 TMHP 가 `DeprecationWarning` 과 함께 새 값(`A_stc`, `eta0_stc`, `a1_stc`)으로 바꿉니다. 생성 뒤에 넣어 집열기에 남아 있으면 `collector A_stc_pipe is a parameter of the former lumped collector model ...` 인 `ValueError` 입니다. 집열기는 TMHP `SolarThermalCollector` 그 자체여야 합니다(하위 클래스의 인스턴스나 다른 객체는 `TypeError`). 어댑터가 읽는 집열기 성능 값(`Q_sol_stc`, `S_sol_stc`, `X_sol_stc`, `Q_stc_w_in`, `Q_stc_w_out`, `Q_stc_pump_w_out`, `Q_l_stc`, `T_stc_w_out_K`, `T_stc_pump_w_out_K`, `T_stc_K`)이 유한하지 않으면 `collector performance Q_sol_stc is not finite`, 빠져 있으면 `collector performance lacks T_stc_K` 처럼 멈춥니다. 어댑터가 읽지 않는 값(설명 문자열, 쓰지 않는 NaN 항 등)은 보지 않습니다.
- `EB_PV_ESS(pv=PhotovoltaicSystem(), ess=None, eta_inv=0.95, T_inv_K=313.15, *, site, start_time, **kwargs)` — PV 배열은 자기 면(`pv_tilt`, `pv_azimuth`)의 일사를 받고, 입사각 보정 뒤 일사가 `I_eff_pv [W/m2]` 로 나옵니다. 전기 부하(`E_tot`)를 PV → 충전 제어기 → DC 버스 → 인버터, 배터리, 계통 순으로 공급합니다. `E_inv_out = η_inv · E_dc_to_inv` 이고 계통 전력 `E_grid_import` 는 인버터 출력에 포함되지 않습니다. 기본 배터리는 `SOC_min` 에서 시작하며, 주어진 배터리의 `SOC_init` 이 `[SOC_min, SOC_max]` 밖이면 `ValueError` 입니다. 모델은 주어진 `pv`·`ess` 를 바꾸지 않습니다. 실행마다 두 장치의 사본을 만들어 그것으로 검사·배치·충전하고, 배터리 사본은 `SOC_init` 에서 시작합니다. `ess` 에 약한 참조 프록시를 주면 그것이 가리키는 배터리를 복사해 씁니다. 가리키는 배터리는 프록시로 읽은 객체 메서드나 `charge`·`discharge` 가 묶인 객체로 확인하고, 확인할 수 없으면(끊긴 프록시 등) `TypeError` 입니다. 그래서 실행 중 충전 상태는 결과 열 `SOC_ess [-]` 에만 나오고, 실행이 성공하든 실패하든 주어진 배터리의 `SOC_ess` 와 두 장치의 값·형은 준 그대로입니다. 장치의 클래스가 정한 복사(`__copy__`)가 장치 자신이나 다른 클래스의 객체를 돌려주면, 그 장치의 수치를 검사하기 전에 그 이름(`pv`, `ess`)을 담은 `TypeError` 입니다. 장치가 클래스의 메서드를 덮는 호출 가능한 값을 스스로 들고 있어도(계측하려고 저장해 둔 바운드 메서드를 `ess.discharge = saved` 로 되돌려 넣은 경우 등) 장치와 속성 이름을 담은 `TypeError` 입니다. 그 값을 인스턴스 속성에 두든, 하위 클래스의 슬롯(`__slots__`)이나 데이터클래스 필드에 두든 같습니다. 사본이 그 값을 함께 가져가 주어진 장치를 충방전하기 때문입니다. 인스턴스 속성이면 `del ess.discharge` 로 지우면 클래스의 메서드를 씁니다. 클래스가 `__delattr__` 를 다시 정의했으면 `del` 이 하는 일은 그 메서드가 정하므로, 오류는 `del vars(ess)["discharge"]` 로 인스턴스 사전에서 지우라고 안내합니다. 슬롯은 비워도 메서드를 가리므로, 그 슬롯이 없는 클래스로 장치를 새로 만듭니다. 다만 데이터클래스가 `slots=True` 로 필드를 슬롯에 두면 그 기본값은 필드에만 남으므로, 그 필드를 슬롯 없이 둔 것과 같이 봅니다. 필드가 자기 기본값으로 물려받은 메서드가 아닌 값을 두면 슬롯에 든 값은 장치의 데이터이고, 기본값이 없거나 물려받은 메서드를 기본값으로 주면 메서드로 봅니다. 부모 클래스의 슬롯을 그대로 쓰는 하위 클래스가 필드를 다시 선언하면 그 하위 클래스의 기본값으로 보고, 중간 클래스가 그 메서드를 다시 정의했어도 더 위 클래스의 메서드를 기본값으로 주면 메서드로 봅니다. 데이터클래스가 기본값 없이 주석만 단 필드(`discharge: Any`)나 상속한 메서드를 기본값으로 준 필드는 그 메서드를 기본값으로 받으므로 메서드로 봅니다. 하위 클래스가 그 기본값을 되풀이해도 같습니다. 그래서 그 필드에 든 값도 막힙니다. `ClassVar` 로 단 이름은 필드가 아니므로(`dataclasses.fields` 에 없음) 그 값이 호출 가능하면 메서드로 봅니다. 부모 데이터클래스의 필드를 데이터클래스인 하위 클래스가 `ClassVar` 로 다시 달아도(같은 기본값을 주든 값 없이 주석만 달든) 그 하위 클래스의 장치에서는 필드가 아니므로 메서드로 봅니다. 필드가 자기 기본값으로 다른 호출 가능한 값(`print` 등)을 두면, 하위 클래스가 같은 기본값을 되풀이해도 그 값은 장치의 데이터입니다. 검사는 파이썬이 속성을 읽는 순서를 따릅니다. 그래서 슬롯이 있으면 인스턴스 사전에 남은 같은 이름의 값(슬롯을 더하기 전에 피클한 장치를 되살린 경우 등)이 아니라 슬롯에 든 값을 봅니다. 클래스가 그 이름에 값을 넣을 때만 가로채는 디스크립터(`__set__` 만 있고 `__get__` 이 없는 호출 가능한 객체)를 두어도, 읽으면 인스턴스 사전의 값이 나오므로 그 값을 봅니다. 이때는 `del` 도 그 디스크립터로 가므로 `del vars(ess)["discharge"]` 로 지웁니다. 클래스가 `__dict__` 나 `__getattribute__` 를 다시 정의해 `vars(ess)` 가 인스턴스 사전을 주지 않을 수 있으면, 오류는 인스턴스 사전에서 직접 지우거나 그 값 없이 배터리를 새로 만들라고 안내합니다. 인스턴스 사전이 `dict` 하위 클래스이면(`ess.__dict__ = Journal(...)`) `del vars(ess)[…]` 가 하는 일은 그 클래스의 `__delitem__` 이 정하므로, 오류는 그 사전의 클래스가 허용하는 방법으로 지우거나 그 값 없이 배터리를 새로 만들라고 안내합니다. 클래스가 `__dict__` 를 속성으로 다시 정의하거나 메타클래스가 클래스의 `__dict__` 를 다르게 보여 줘도, 파이썬 자체의 인스턴스 사전과 클래스 이름공간을 읽어 검사합니다. 그렇게 읽을 수 없는 클래스이거나, 인스턴스 사전이나 MRO 에 있는 클래스 이름공간의 키가 `str` 그 자체가 아니면(`str` 하위 클래스·정수 포함) `TypeError` 입니다. 파이썬이 그런 이름공간에서 이름을 찾을 때 그 키의 `__eq__` 를 부를 수 있기 때문입니다. 검사는 키의 `__hash__`·`__eq__` 를 부르지 않습니다. 클래스가 그 메서드를 `functools.partialmethod`·`functools.singledispatchmethod` 같은 디스크립터로 정의해도 같습니다. 호출할 수 없는 값은 장치의 데이터라 그대로 둡니다. 예를 들어 `functools.cached_property` 가 저장해 둔 값은 됩니다. `Xc_sys_tot` 은 호스트 항 `Xc_tank`, `Xc_mix`, `X_c_pv`, `X_c_ctrl`, `X_c_ess`, `X_c_inv` 와 서브시스템 파괴 합 `Xc_sub [W]` 의 합이고, 그중 하나라도 NaN 이면 NaN 입니다. `Xc_sub` 은 `calc_exergy` 를 가진 모든 서브시스템이 선언한 파괴(`SubsystemExergy.Xc`, 아래 [결합 계약](#서브시스템-결합-계약))를 구간마다 한 번씩 더한 값이고, `calc_exergy` 가 없는 서브시스템은 0 을 보탭니다(그 파괴는 `Xc_tank` 안에 있음). 그래서 내장 집열기든 사용자 장치든 같은 규칙으로 한 번만 들어갑니다. 예를 들어 탱크 안 전기 보조 히터를 사용자 서브시스템으로 붙인 3시간 실행에서 `Xc_sys_tot` 은 두 스텝에서 5,150.430 W, 4,132.955 W 로 경계 수지(입력 엑서지 − 생산물 − 손실 − 저장)와 같습니다. PV·배터리 값은 붙일 때와 실행마다 검사하며, 틀리면 그 필드 이름(`pv.eta_ctrl` 등)을 담은 `ValueError` 입니다. 효율(`eta_pv`, `eta_ctrl`, `alp_pv`, `eta_ess_chg`, `eta_ess_dis`)은 유한하고 (0, 1], 방향(`pv_tilt`, `pv_azimuth`)·`b0_pv`·`albedo` 는 유한한 실수(범위는 TMHP 가 봄), 면적·용량(`A_pv`, `C_ess_max`)과 `h_o` 는 유한한 양수, 온도(`T_ref_pv_K`, `T_ctrl_K`, `T_ess_K`)는 유한하고 0 K 초과, `beta_pv` 는 유한, 충전 상태 한계는 `0 ≤ SOC_min < SOC_max ≤ 1` 이어야 합니다. 모든 값은 먼저 실수여야 하고(`'0.9'`, `True`, `None` 은 `pv.eta_ctrl must be a real number` 처럼 이름을 담은 `ValueError`), `SOC_min`·`SOC_max`·`SOC_init` 은 셋 다 실수인지 본 뒤에 비교합니다. `SOC_min = SOC_init = 0` 은 됩니다. PV 성능 결과와 배터리 충방전 결과에서 읽는 항(`E_ctrl_out`, `X_c_ctrl`, `SOC_ess` 등)은 돌려받은 그대로 유한한 실수인지 보고, 그 Python float 로 배선 분기·DC 수지·충전 상태 한계 비교·결과 행을 계산합니다. 항이 빠졌거나 `bool`·복소수·시간 간격·NaN·무한대이면 `battery discharge result SOC_ess = True (bool) is not a finite real number in the piece starting at 0.0 s` 처럼 장치·항·구간을 담은 `ValueError` 입니다(예전에는 `np.float16` 제어기 출력 3,000 W 가 3,000.5 W 부하와 그 정밀도로 비교되어 DC 수지에서 0.5 W 가 사라졌고, `True` 충전 상태가 1.0 으로 공개되었습니다). 결과를 내기 전에 장부도 검사합니다. 장부 값이 유한하지 않거나, 충전 제어기·배터리·인버터 파괴(`X_c_ctrl`, `X_c_ess`, `X_c_inv`)가 `−1e-6 W`(`DESTRUCTION_TOL_W`)보다 작거나, 충전 상태가 한계를 벗어나면 그 항목 이름을 담은 `ValueError` 로 멈춥니다. `X_c_pv` 는 유한성만 봅니다. 고정된 TMHP PV 모델의 복사 엔트로피 상관식(`k·I^0.9`) 때문에 일사가 거의 0 일 때 유효한 입력에서도 조금 음수가 나오기 때문입니다(확산 1e-6 W/m² 만 받는 수평 기본 배열, 사점 20 °C 에서 −3.48e-6 W; 1e-3 W/m² 위에서는 양수). 이 값은 TMHP 쪽 문제이고 여기서 고치지 않습니다. PV·배터리가 부하를 덮고 남은 차이가 `1e-9 · max(부하, 1 W)` 이하이면 `/η·η` 반올림 오차로 보고 `E_grid_import = 0` 으로 둡니다. 분모가 이 허용오차 이하인 `cop_grid`·`ex_eff_sys` 는 NaN 입니다.
- 집열기와 PV 배열은 TMHP 의 `SolarThermalCollector`·`PhotovoltaicSystem` 그 자체여야 합니다. 하위 클래스의 인스턴스는 `TypeError` 입니다. 집열기가 클래스의 메서드를 덮는 호출 가능한 값을 스스로 들고 있어도(저장해 둔 바운드 메서드를 `c.plane_irradiance = saved` 로 되돌려 넣은 경우 등) 장치와 속성 이름을 담은 `TypeError` 입니다. 모델이 계산에 쓰는 집열기 사본이 그 값을 함께 가져가, 배치한 시계와 검사한 정격 대신 주어진 집열기의 것으로 계산하기 때문입니다. 서브시스템으로 준 집열기, 집열기 어댑터, `calc_stc_performance` 가 모두 같고, `del c.plane_irradiance` 로 지우면 클래스의 메서드를 씁니다.

---

### `GasBoiler`

저탕조 없이 연소실이 상수를 `T_comb_setpoint` 까지 데우고 혼합 밸브로 `T_serv_w` 를 급탕하는 모델입니다.

#### 정적/동적 해석 메서드
- `analyze_steady(T0, Q_heat_target, return_dict=True)`: `Q_heat_target` [W] 은 물에 전달하는 열입니다. 점화 하한 `Q_comb_load_threshold`(기본 100 W) 이하는 정지 상태입니다. 이 하한은 생성 뒤 바꿔도 호출마다 검사하며, 유한하고 0 이상의 실수가 아니면 `ValueError` 입니다(예전에는 NaN 하한에서 −1,000 W 목표가 켜져 음의 유량과 −984.947 W 파괴가 나왔습니다). 켜진 경우 연소실 유량을 목표 열에서 `dV = Q / (ρ c (T_set − T_sup))` 로, 급탕 유량을 밸브 비율에서 구하므로 에너지·엔트로피·엑서지 수지가 닫힙니다.
- 생성자는 `0 < eta_comb ≤ 1`, 유한한 온도와 0 이상의 급탕 유량을 요구합니다(아니면 `ValueError`). `analyze_steady`·`analyze_dynamic` 도 호출마다 같은 검사를 다시 하고(`validate_configuration`), 켈빈 값은 섭씨 속성에서 계산하므로 생성 뒤 `T_sup_w` 등을 바꾸면 그 값을 씁니다. `analyze_steady` 의 `T0` 는 유한하고 0 K 초과, `Q_heat_target` 은 유한해야 합니다.
- `analyze_dynamic(simulation_period_sec, dt_s, dhw_usage_schedule, T0_schedule, heater_capacity_const=None, heater_capacity_schedule=None, result_save_csv_path=None)`: `dhw_usage_schedule` 은 매일 반복되며 스텝마다 그 스텝 구간의 평균을 씁니다. 용량 인자는 물에 전달하는 최대 열 [W] (연료 입력이 아님)이며 둘 중 하나만 줄 수 있습니다. 준 용량은 유한하고 0 이상이어야 합니다(NaN·무한대는 `ValueError`). 둘 다 주지 않으면 용량 제한이 없습니다. `T0_schedule` 은 유한하고 0 K 초과여야 합니다. 저탕조가 없으므로 용량은 스텝 평균 수요가 아니라 그 순간의 급탕 수요에 걸립니다. 스텝 안에 급탕 비율이 다른 구간이 여럿이면 구간마다 `min(수요, 용량)` 을 구해 시간 평균합니다. 그래서 2시간 스텝에 용량을 넘는 1시간 피크와 1시간 무급탕이 있으면, 피크 동안의 부족분이 스텝 평균으로 보고됩니다(평균 수요가 용량 아래여도 숨지 않습니다). 용량이 수요보다 작으면 출구·급탕 온도는 유지하고 급탕 유량을 줄이며, 부족분을 `dV_w_serv_unmet [m3/s]` 와 `Q_w_serv_unmet [W]` 로 보고합니다. `Q_w_serv_unmet` 은 목표 급탕 열 `ρ c dV_req (T_serv − T_sup)` 에서 실제로 공급한 열을 뺀 값이라, `T_comb_setpoint` 가 `T_serv_w` 보다 낮아 덜 데운 물도 부족 열로 셉니다. `T_comb_setpoint ≤ T_sup_w` 이면 생성 시 `ValueError` 입니다.

#### 주요 출력 속성 (결과 DataFrame 내)
- **에너지 항목**: `E_NG` (가스 입력), `Q_exh` (배기 손실), `Q_w_comb_out`·`Q_w_sup` (연소실 출입 물의 에너지)
- **엑서지 항목**: `X_NG = 0.93 E_NG`, `X_exh`, `X_c_comb` (연소실 엑서지 파괴)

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

`enex_analysis.solar_assisted_gas_boiler.SolarAssistedGasBoiler` 는 `GasBoilerTank` 의 얇은 하위 클래스입니다(물리 구현은 하나). 생성자는 `GasBoilerTank` 인자에 `stc` (TMHP `SolarThermalCollector`), `stc_mode` (`"tank_circuit"` 또는 `"mains_preheat"`; 그 밖의 값은 `ValueError`), `preheat_schedule` (펌프 운전 창; 기본 `None` 이면 예열 배치는 집열기의 `preheat_start_hour`–`preheat_end_hour` 를 TMHP 처럼 자정을 넘지 않는 `시작 ≤ 시각 < 끝` 으로(창 경계는 하나씩 가장 가까운 마이크로초로 반올림하고, 경계점은 float 비교로 스텝 시작보다 `BREAKPOINT_TOL_S` = 1 µs 넘게 뒤, 스텝 끝보다 1 µs 넘게 앞, 앞서 남긴 경계점보다 1 µs 넘게 뒤일 때만 스텝을 나누며, 조각마다 중점의 창 값을 씁니다. enex 는 중점을 초 단위로 Python float 시각과 비교하고 TMHP `is_preheat_on` 은 시 단위로 장치에 담긴 시각과 비교하므로, 경계 근처나 정밀도가 낮은 NumPy 시각에서는 두 판정이 어느 쪽으로든 다를 수 있습니다. 예는 아래 「스텝 안의 부분 구간」), 탱크 루프는 제어기만으로 운전. 명시한 창은 자정을 넘을 수 있음), 기본 일사 스케줄 `I_DN_schedule`·`I_dH_schedule`, 그리고 집열기가 있으면 필수인 `site`·`start_time` 을 더합니다(빠지면 생성 때 `MissingSolarClockError`. 준 값은 그보다 먼저 봅니다: `None` 이 아닌데 `Site` 가 아닌 `site` 는 `TypeError`, 현지 표준시 자정이 아닌 `start_time` 과 `site` 없이 준 시간대 붙은 `start_time` 은 `ValueError`). `analyze_dynamic(simulation_period_sec, dt_s, T_tank_w_init_C, dhw_usage_schedule, T0_schedule, I_DN_schedule=None, I_dH_schedule=None, tank_level_init=1.0, result_save_csv_path=None, T_sup_w_schedule=None)`.

### `GasBoilerTank`

`enex_analysis.gas_boiler_tank.GasBoilerTank` — 연소실 열 `Q_comb_w = η E_NG` (`burner_capacity` 는 물에 전달하는 열 [W])로 저탕조를 데우는 동적 모델입니다. `stc=`·`stc_mode=`·`stc_schedule=` 로 집열기를, `uv=` 로 UV 램프를 붙입니다. `C_tank_wall` [J/K] (기본 0), `tank_level_min` (기본 0.05) 를 받고, 집열기를 붙이면 `site`·`start_time` 이 필수입니다(빠지면 생성 때 `MissingSolarClockError`. 준 값은 그보다 먼저 봅니다: `None` 이 아닌데 `Site` 가 아닌 `site` 는 `TypeError`, 현지 표준시 자정이 아닌 `start_time` 과 `site` 없이 준 시간대 붙은 `start_time` 은 `ValueError`). 예전의 `T_stc_w_max_C` 는 없앴습니다(집열기의 `T_stc_boil` 보호가 대신합니다). 보충 정책과 결과 열은 아래 동적 절과 같습니다. `analyze_steady` 결과에는 `T_tank_w_in [°C]` (상수), `T_mix_w_out [°C]`, 유량 열(`dV_mix_w_out`, `dV_tank_w_out`, `dV_tank_w_in`, `dV_mix_sup_w_in`; 흐름이 없으므로 NaN)이 있습니다. `analyze_dynamic(..., T0_schedule, tank_level_init=1.0, result_save_csv_path=None, *, I_DN_schedule=None, I_dH_schedule=None, T_sup_w_schedule=None)`.

엑서지 위상:
- 연소실(열전달 경계): `Xc_comb = X_NG − X_exh − X_comb_w`, `X_NG = 0.93 E_NG`, `X_comb_w = Q_comb_w (T_tank − T0)/T_tank_K`. 사점과의 온도차는 두 섭씨 온도의 차로 구하므로(배기 `X_exh`, 탱크 손실 `X_tank_loss`, 집열기 손실 `X_l_stc` 도 같습니다) 사점 가까이에서도 자릿수와 부호를 잃지 않습니다. 예전의 `1 − T0_K/T_K` 는 두 켈빈 값이 맞물려, `T0 = 20` °C 에서 1.4e-14 K 떨어진 물의 엑서지가 0, 1e-9 K 에서 상대 1.85e-5 작았고, 보통 실행에서도 계수가 상대 9.4e-13 까지 어긋났습니다. 상수는 연소실을 지나지 않으므로 탱크 입구에서 한 번만 셉니다.
- 탱크: `Xc_tank = X_comb_w + X_tank_w_in + 서브시스템 유입 − X_tank_w_out − X_tank_loss − Xst_tank − 서브시스템 유출`.
- 효율 `X_eff_sys = X_comb_w / X_tot` (정의 변경 없음, `X_tot = X_NG + 서브시스템 구입 전력`).
- 집열기를 붙이면 일사의 엔트로피는 TMHP `SolarThermalCollector` 가 집열기 면의 성분으로 `S_sol_stc = Q_sol_stc · (k_D G_b^0.9 + k_d (G_sky + G_gnd)^0.9) / G_T` [W/K] 로 계산합니다(`G_T` 는 면 전체 일사, `k_D = 0.000462`, `k_d = 0.0014`, `tmhp.constants`). 집열기 엑서지 열(`X_sol_stc`, `Xc_stc` 등)은 이 값에서 나옵니다.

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
켈빈 값은 `*_K` 속성(`T0_K`, `T_a_int_out_K` 등)에 따로 둡니다. 그래서 같은 인스턴스로 다시 불러도 결과가 같습니다. 유도 온도(출구·냉매)의 켈빈 값은 저장된 섭씨 값에 273.15 를 더하지 않고, 그 입력과 부호 붙인 접근 온도차와 273.15 의 정확한 합을 한 번 반올림해 구합니다. 저장된 섭씨 값은 그 간격(−273.15 °C 부근 5.7e-14 K)으로 반올림되어 있어, 절대영도 가까이에서는 켈빈 값의 큰 부분을 잃습니다(예전에는 실내 −273.1499999999675 °C, 냉매 오프셋 3.3e-18 K 의 냉방이 냉매를 실내 온도로 저장해 실제 Carnot COP 를 넘는 COP 를 받아들이고 `X_eff = 1.0000000114` 를 냈습니다).

모든 스칼라 입력은 `system_update()` 시작 때 Python `float` 로 바뀝니다(NumPy `float16`·`float32`·`float64`·정수는 같은 값의 Python float 와 같은 결과를 내고, `bool`·`None`·문자열·복소수·배열과 NumPy `timedelta64`·`datetime64` 는 `TypeError` 이고, float64 범위를 넘는 정수(`10**400`)는 속성 이름을 담은 `ValueError` 입니다. 기간은 어떤 단위로도 수가 아닙니다: `timedelta64(500, "ns")` 는 500 초 또는 이름 없는 `TypeError` 가 되었습니다). 냉매 온도차는 입력(`T_a_room − T0` 와 두 냉매 접근 온도차)의 정확한 합이므로 1e-15 K 도 온도차이고, 저장된 섭씨 냉매 온도가 같아도 입력의 차가 있으면 온도차입니다(`T0 = T_a_room = 1e20` °C 에서 8191 K 의 두 냉매 오프셋은 같은 온도로 저장되지만 온도차는 16382 K). 정확히 0 이면 `ValueError` 입니다. Carnot COP 는 이 온도차로 구하므로, 저장 온도의 차가 실제보다 작아 Carnot COP 를 넘는 COP 를 받아들이지 않습니다(예전에는 같은 온도에서 8191 K·24575 K 오프셋의 냉방이 실제 Carnot COP 3.05e15 를 넘는 COP 4.58e15 로 돌았습니다). 변환 뒤 모든 스칼라 입력은 유한해야 하며, NaN 이나 무한대는 `Off` 분기보다 먼저 속성 이름을 담은 `ValueError` 로 거부됩니다(`simulate_ashp_step` 은 이를 `Error` 행으로 돌려줍니다). 예전에는 무한대 외기온이 NaN 엑서지의 Off 행을, 무한대 부하가 전력 무한대·실내 유량 0 의 Cooling 행을 성공으로 돌려주었습니다. `COP_ref` 만은 예외로, 히트펌프가 돌 때에만 COP 검사가 확인합니다: Off 는 COP 상관식을 계산하지 않으므로 `COP_ref` 를 쓰지도 검사하지도 않고, 운전 중 NaN·무한대 `COP_ref` 와 0 이하의 유한한 `COP_ref` 는 원인을 `COP_ref` 로 밝힌 `ValueError` 입니다. 정격 용량 `Q_r_max` 는 Off 를 포함해 양수여야 합니다(아니면 `ValueError`). 예전에는 음수 용량이 부분부하율 하한 0.2 로 잘려 오류 없이 냉방 COP 2.69·난방 COP 3.77 을 냈습니다.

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
- `X_c_exh` (float): 외부 유닛 배기 공기가 외기와 섞이며 잃는 엑서지 [W]. 실외기 입구 공기가 사점 상태이므로 실외 공기가 코일에서 얻은 엑서지 `X_out_ext` 와 같은 값입니다.
- `X_in`, `X_out`, `X_c` (float): 입력(전력 합), 제품(실내 공기가 코일에서 얻은 엑서지 `X_out_int`), 총 파괴 `X_in − X_out` [W]. `X_c = X_c_int + X_c_r + X_c_ext + X_c_exh`
- `X_eff` (float): 엑서지 효율 `X_out / X_in` [-]

**밸런스 (`exergy_balance`):** 내부 유닛, 냉매 루프, 외부 유닛, 배기 공기 혼합. 입구 공기 엑서지는 각 유닛의 `in` 에 있고, 각 항목은 `in − con − out = 0` 으로 닫힙니다. 공기 엑서지의 변화는 두 흐름 엑서지의 차가 아니라 송풍량 열수지의 온도차로 직접 계산한 값이므로, 공기가 지나는 항목은 반올림 오차만큼 어긋나며 그 크기를 흐름 엑서지의 간격으로 보장하지 않습니다. 시험한 격자에서 관측한 최대 잔차는 두 모드, 외기 −15, −5, 0, 2, 7, 15, 20, 25, 32, 35, 40 °C, 실내 18, 20, 22, 26 °C, 100, 1000, 3000, 6000, 12000, 20000 W(494회)에서 9.1e-13 W, 두 모드, 외기 −15~40 °C 와 실내 18~26 °C 를 1 K 간격으로 20000 W(882회)에서 1.8e-12 W 였고, 큰 흐름 엑서지 간격의 최대 18배였습니다. 아래 `T0 = 1e20` °C 냉방 사례의 실내 유닛은 −256 W(흐름 엑서지 9.3e17 W 의 간격 둘) 어긋납니다.

**Off 와 오류:**
- `Q_r_int = 0` 이면 히트펌프를 계산하지 않고 운전 출력(동력·유량·`COP`·`COP_sys`·`X_eff`·엑서지)이 모두 0 입니다(NaN 없음). 입력값(쓰지 않는 `COP_ref` 포함: NaN 을 넣으면 NaN 그대로)과 유도 온도는 값을 유지합니다. 음수 `Q_r_int` 는 `ValueError`.
- 유한한 입력에서 나온 유도 온도(실내기·실외기 출구, 냉매 온도와 그 켈빈 값)가 float64 를 넘쳐 유한하지 않으면 Off 를 포함해 그 이름과 입력을 담은 `ValueError` 입니다(예전에는 냉방 Off `T0 = 1e308` °C, `dT_a_ext = 9e307`, `dT_r_ext = 1e308` 이 출구·냉매 온도 `inf` 의 Off 행이었습니다). 운전 중 공기 엑서지는 `x = (T − T0)/T0_K` 로 `c_a·ρ_a·dV·T0_K·(x − log1p(x))` 입니다. `T − T0` 는 입력에서 만듭니다: 실내 입구는 `T_a_room − T0`, 실외 입구는 0, 실내 출구는 `T_a_room − T0` 와 부호 붙인 `dT_a_int` 의 정확한 합, 실외 출구는 부호 붙인 `dT_a_ext` 입니다(저장 출구는 그 섭씨 온도의 간격으로 반올림되어 있습니다). `x > 0.5` 에서는 그 식대로, `−0.5 < x ≤ 0.5` 에서는 `x − log1p(x)` 가 상쇄로 자릿수를 잃으므로 `(T − T0)²/T0_K` 에 `(x − log1p(x))/x²` 의 급수를 곱합니다(`T0 = T_a_room = 1e20` °C 에서 −10 K 인 실내 출구는 `x − log1p(x)` 로 0 W 이고, 바른 값은 2.95e-16 W). `x ≤ −0.5` 이면 `1 + x` 가 온도비 `T_K/T0_K` 의 자릿수를 잃으므로 그 비의 로그를 직접 써서 `x − ln(T_K/T0_K)` 로 계산합니다(예전에는 냉방 `T0 = 2e17` °C, `Q_r_int = 1e-13` W 가 `X_eff = 1.794` 를 냈습니다. 바른 값은 0.8404). 세 식 모두 `c_a·ρ_a·dV` 를 뺀 단위 유량의 값 `(T − T0) − T0_K·log1p(x)`, `(T − T0)²·S(x)/T0_K`(`S` 는 그 급수), `(T − T0) − T0_K·ln(T_K/T0_K)` 를 먼저 구하고, `c_a`, `ρ_a`, `dV` 와의 곱을 정확한 값에서 한 번 반올림합니다(급수 식은 제곱과 `T0_K` 나눗셈도 그 곱에 넣습니다). 그래서 곱은 참값이 넘치거나 언더플로할 때만 그렇게 됩니다. 왼쪽부터 곱하면 `c_a·ρ_a·dV·T0_K` 가 비정규수가 된 뒤 큰 인수가 그 오차를 키웠습니다: 사점이 절대영도보다 5.7e-14 K 높고 실내 공기가 1e281 °C 인 냉방은 `c_a·ρ_a·dV·T0_K = 1.13e-319` 에서 실외 출구 엑서지가 3.97360e-25 W 대신 3.97367e-25 W(상대 1.7e-5)였습니다. 단위 유량의 값이 float64 를 넘고 곱은 넘지 않으면(실내 20 °C, `T0 = 1.7e308` °C 에서 1.2e311 K) 2⁻⁶⁴ 를 곱한 꼴로 구해 곱에서 되돌리고, 온도비가 가장 작은 정규수보다 작으면 그 로그를 `ln T_K − ln T0_K` 로 구합니다(절대영도보다 5.7e-14 K 높은 실내 공기와 `T0 = 1e308` °C 의 비는 유효 숫자 두 자리의 5.7e-322 라, 그 로그로 구한 두 실내 흐름 엑서지가 상대 6.2e-7 어긋났습니다). `x` 가 float64 를 넘으면 `ln(1 + x)` 를 같은 값 `ln T_K − ln T0_K` 로 구합니다(사점이 절대영도보다 5.7e-14 K 높은 냉방에서 4e302 °C 실내 공기는 `x` 가 inf 이고 흐름 엑서지는 유한합니다. 예전에는 이 운전이 실패했습니다). 엑서지 곱이 넘치면 그 공기 흐름과 유량, 온도, `x` 를 밝힌 `ValueError` 입니다(냉방 `T_a_room = 1e306` °C, `dT_r_int = 1e306` K, `COP_ref = 2e304` 는 COP 0.7626 에서 실내기 두 공기 엑서지가 inf, `X_c_int`·`X_c`·`X_eff` 가 NaN 인 채 엑서지 수지까지 낸 성공이었습니다). 공기가 코일에서 얻는 엑서지(실내 `X_out_int` = `X_out`, 실외 `X_out_ext` = `X_c_exh`)는 두 흐름 엑서지의 차가 아니라 입구 온도와 송풍량 열수지의 온도차로 직접 계산합니다: `c_a·ρ_a·dV·(D − T0_K·ln(1 + r))`, `r = D/T_in_K` 이고 `D` 는 송풍량을 정한 온도차에 방향을 붙인 값입니다(냉방 실내 `−dT_a_int`·실외 `+dT_a_ext`, 난방 실내 `+dT_a_int`·실외 `−dT_a_ext`). 저장된 출구는 섭씨 온도의 float64 간격으로 반올림되어 `D` 와 다를 수 있습니다: `T0 = 1e24` °C, `Q_r_int = 1e-20` W 에서 `dT_a_int = 1.8e-15` K 냉방은 출구가 입구보다 3.55e-15 K 낮게 저장되고, 저장 출구로 구한 변화는 `X_out = 66.79` W, `X_eff = 1.617`, `X_c = −25.49` W 였습니다(바른 값 33.84 W, 0.819, +7.46 W. 1e-15 K 냉방은 32.68 W 대신 0 W). `r ≤ 0.5` 에서는 `D·(T_in − T0)/T_in_K + T0_K·g(r)`, `g(r) = r − ln(1 + r) ≥ 0` 으로 계산합니다. `g` 는 `−0.5 < r ≤ 0.5` 에서 급수로, `r ≤ −0.5` 에서는 `1 + r` 가 비의 자릿수를 잃으므로 저장 출구의 비로 `r − ln(T_out_K/T_in_K)` 를 씁니다. `r > 0.5` 에서는 `D − T0_K·log1p(r)` 이고, `r` 이 float64 를 넘으면 `log1p(r)` 대신 같은 값 `ln T_out_K − ln T_in_K` 를 씁니다(절대영도보다 5.7e-14 K 높은 실내 공기를 1e300 K 데우는 난방은 `r = 1.76e313` 이 inf 로 넘치고 그 로그는 721.27 입니다. 예전에는 이 운전이 실패했습니다). 각 항은 `c_a·ρ_a·dV` 를 넣은 정확한 곱과 몫을 한 번 반올림해 구하므로(첫 항 `c_a·ρ_a·dV·D·(T_in − T0)/T_in_K`, 급수 항 `c_a·ρ_a·dV·T0_K·D²·S(r)/T_in_K²`), 참값이 넘치거나 언더플로할 때만 그렇게 됩니다. 단위 유량의 급수 항 `D²·S(r)/T0_K` 는 비정규수일 수 있어(`T0 = T_a_room = 1e306` °C, 0.07 K 냉방에서 제곱을 나눈 중간값 `D²/T0_K` 가 4.9e-309 K, 거기에 `S(r) ≈ 0.5` 를 곱한 항이 2.45e-309 K) 먼저 구하면 그 간격만큼(상대 3.1e-16) 어긋났습니다. 한 항이 넘쳐도 변화가 넘치지 않을 수 있으면 두 항을 2⁻⁶⁴ 배로 더하고, `D − T0_K·log1p(r)` 가 float64 를 넘으면 같은 배율로 구합니다. 비나 몫을 먼저 구하면 첫 항도 어긋났습니다(예전에는 냉방 `T0 = 3e306` °C, `T_a_room = 1e306` °C, `COP_ref = 4e304`, `Q_r_int = 1e-36` W, `dT_a_int = 2.6e-18` K 에서 `r` 이 비정규수로 반올림되어 첫 항이 5.2e-18 K 대신 9.88e-18 K, `X_eff = 1.840` 이었습니다. 바른 값 0.9685). 실외기 입구는 사점이라 첫 항이 0 이고, 배기 파괴는 음수가 되지 않습니다(예전에는 `T0 = 0` °C 에서 4.9e-16 K 냉방이 +1.07e-43 W 대신 −2.41e-41 W). 흐름 엑서지 하나하나가 변화보다 훨씬 클 수 있기 때문에 차로 구하지 않습니다(예전에는 냉방 `T0 = 1e20` °C, `Q_r_int = 1e-16` W, `dT_a_int = 7·2⁻⁴⁴` K 에서 두 흐름이 각각 약 9.3e17 W 라 그 간격 128 W 로 반올림되어 `X_out = 128` W, `X_eff = 3.099`, `X_c = −86.7` W 를 냈습니다. 바른 값은 31.98 W, 0.774, 9.32 W). 입구·온도차·사점을 정확한 실수로 본 100자리 값과 비교하면, `eps·max(|T_in − T0|, |T_out − T0|, |D|)` 단위의 최대 오차는 보통 입력, 사점 1 K 안의 입구, 사점을 가로지르는 변화에서 0.21, 0.43, 1.18 이었고(`D − T0_K·log1p(r)` 은 1.64, 1.71, 2.01), 사점에서 먼 입력에서는 비슷했고(0.34 대 0.40), 절대영도 가까운 공기에서는 같은 출구 켈빈 값의 비를 쓰는 그 식과 같았습니다. 흐름 엑서지 `X_a_*` 는 저장 온도에서 계산하되 사점과의 온도차는 위처럼 입력에서 만듭니다. 냉매 열이 나르는 엑서지 `X_r_*` 는 `Q·(T_r − T0)/T_r_K` 로 계산합니다. 분자 온도차는 입력에서 만들고(실외는 부호 붙인 `dT_r_ext`, 실내는 `T_a_room − T0` 와 부호 붙인 `dT_r_int` 의 정확한 합), 곱과 몫은 첫 항과 같이 정확한 값을 한 번 반올림해 구합니다(예전에는 저장된 켈빈 온도로 `1 − T0_K/T_r_K` 를 구해, 냉방 `T0 = 1e40` °C, `Q_r_int = 1e-16` W, `dT_a_ext = 1e20` K, `dT_r_ext = 2e20` K 에서 `T_r_ext_K` 가 `T0_K` 와 같게 저장되어 `X_r_ext` 가 82.6 W 대신 0, 실외 유닛 파괴가 +61.98 W 대신 −20.62 W 였습니다. `T0 = T_a_room = 0` °C, 냉매 오프셋 2e-15 K 에서는 두 모드 모두 실내 유닛 파괴가 +5.49e-68 W 대신 −1.83e-68 W). 이 값이 유한하지 않으면 그 공기 흐름, 입구·온도차·출구, 사점, `r`, 식, 유량을 밝힌 `ValueError` 입니다. 운전 출력, 냉매·공기 엑서지, 구성요소별 엑서지 항, `X_eff` 가 모두 유한해야 엑서지 결과를 냅니다. 아니면 처음 유한하지 않은 값의 이름과 식을 밝힌 `ValueError` 이고, 엑서지 결과(냉매 엑서지 `X_r_*`, 공기 엑서지 `X_a_*`, 구성요소별 항, `X_eff`, `exergy_balance`)는 하나도 남지 않습니다. 그 실행이 구한 유도 온도와 운전 출력은 남습니다.
- 보장 범위: 운전 중 `Q_r_int` 와 압축기 전력 `E_cmp = Q_r_int / COP`, 그리고 0 이 아닌 실외 코일 열 `Q_r_ext` 는 float64 의 가장 작은 정규수 2.2250738585072014e-308 W 이상이어야 합니다. 그 아래의 float64 는 작을수록 유효 자릿수가 줄어(5e-324 에서 한 자리) 상대 정밀도를 다 갖지 못하므로, 송풍량 열수지를 상대 허용치로 맞출 수 없고 엑서지 항도 그 정밀도를 잃습니다. 그런 전력은 그 이름과 값, 입력을 밝힌 `ValueError` 로 거부합니다(예전에는 냉방 `T0 = 1e24` °C, `Q_r_int = 5e-324` W 에서 실내 공기가 부하의 1.477배를 나르는데도 둘이 같은 와트로 반올림되어 `X_eff = 1.220` 이었고, 난방 4.4e-323 W 는 1.5 였습니다. 냉방 `T_a_room = 2e-20`, `dT_r_int = 1e-20`, `dT_a_int = 5e-21`, `T0 = 1e-20`, `dT_r_ext = 1e-20`, `dT_a_ext = 5e-21` °C·K, `COP_ref = 1e20`, `Q_r_int = 1e-305` W 는 COP 1.59e20 에서 압축기 전력이 0 W 로 거부됩니다). `Q_r_ext` 가 정확히 0 인 난방 `COP = 1` 은 받아들입니다. 압축기 전력이 늘 양수이므로 `COP_sys` 의 분모는 0 이 되지 않습니다. 전력이 정규수여도 엑서지 항(예: 아주 작은 냉매 온도차의 `X_r_*`)은 비정규수일 수 있고, 그때 그 항의 오차는 상대가 아니라 비정규수 간격 몇 개의 절대 크기입니다.
- 상관식이 물리적으로 불가능한 COP 를 내면 원인과 입력값을 담은 `ValueError` 를 냅니다. 냉방과 난방은 같은 검사를 거칩니다: 상관식 계산이 float64 를 넘칠 때(난방 `T0 = 1e200` °C 는 `OverflowError` 가 아니라 입력값을 담은 `ValueError` 이고, `simulate_ashp_step` 은 `Error` 행으로 돌려줍니다), 운전 중인 냉방의 유한한 `COP_ref` 가 0 이하일 때(상관식이 쓰기 전에 `COP_ref` 를 밝혀 거부합니다; 예전에는 실내 −15 °C, 외기 0 °C, 6000 W, `COP_ref = −0.5` 에서 음의 온도 계수와 부호가 상쇄되어 COP 3.18 을 돌려줬습니다), 상관식 분모가 0 이 되어 COP 가 유한하지 않을 때(예: 실내 10 °C, 외기 −38 °C 냉방), 냉방 COP ≤ 0, 냉매 온도차(냉방은 `T_r_ext − T_r_int`)가 0 이하라 Carnot COP 가 정의되지 않을 때(운전 중인 냉방은 `T0 ≤ T_a_room − dT_r_int − dT_r_ext` 일 때로, 실내 20 °C 와 기본 오프셋에서 외기 ≤ −10 °C; 실내 15 °C 에서는 외기 −10 °C 도 COP 8.03 으로 계산되고, 실내 25 °C 에서는 −9.9 °C 도 거부됩니다), 냉매 온도 사이 Carnot COP 초과. 입력의 정확한 Carnot COP 이하이면 받아들입니다(같으면 가역 냉매 회로입니다): 온도차와 실내 냉매 켈빈 값은 입력(과 273.15 의 float64 값)의 정확한 합이고, `COP·온도차 > T_r_int_K` 를 반올림 없이 정확한 유리수로 비교합니다. 몫 `T_r_int_K/온도차` 를 반올림해 비교하면 한계가 비정규수일 때 실제보다 크게 반올림되어, 예전에는 실내 −273.1499999999999 °C, `T0 = 1.7e308` °C 냉방이 정확한 한계 3.3437e-322 보다 0.48% 큰 COP 3.36e-322 로 `X_eff = 1.00476` 을 냈고, 한계 2.53e-324 를 95% 넘는 COP 5e-324 는 냉매 회로 파괴가 전기 입력의 −0.95 배였습니다. 오류 문구에는 COP 와 한계를 float64 로 나타낸 값을 그대로 밝힙니다. COP 가 정확한 Carnot COP 이하이면 정확한 유량에서 정확한 산술로 계산한 효율은 1 이하입니다(팬과 코일의 손실이 있으면 1 보다 작습니다). 실제 유량은 실내 송풍량 열수지의 허용치만큼 어긋날 수 있어, 반올림이 `X_eff` 를 1 위로, `X_c` 를 0 아래로 밀 수 있습니다. 그 한계는 Carnot COP 에서 바로 나옵니다. 모델의 유량·팬 전력·COP 에서 정확한 산술로 보면, 공기가 나르는 열은 냉방 `Q_r_int − E_fan_int + t`, 난방 `Q_r_int + E_fan_int + t` 이하입니다(`t` 는 수지의 정확한 잔차). 공기는 입구와 실내 냉매 사이의 온도에 있고 실외 냉매는 사점 너머에 있으므로(입력 검사의 `dT_r_int > dT_a_int`, `dT_r_ext > 0` 과 양의 켈빈 값이 보장합니다) 단위 열당 공기의 엑서지 이득은 `1/COP_Carnot = 온도차/T_r_int_K` 이하이고, `X_in ≥ Q_r_int/COP + E_fan_int ≥ Q_r_int/COP_Carnot + E_fan_int` 입니다. 팬 열은 상쇄되므로(난방은 `COP ≥ 1` 에서 나오는 `COP_Carnot ≥ 1` 이 필요합니다) `X_out − X_in ≤ t/COP_Carnot`, 곧 `X_eff ≤ 1 + t/Q_r_int`, `−X_c ≤ (t/Q_r_int)·X_in` 입니다. `Q_a_int` 로 나누지 않으므로 팬 열이 부하를 상쇄해도(냉방 `Q_r_int = 200` W, `dT_a_int = 1e-17` K 에서 `E_fan_int = 200` W, `Q_a_int = 0`) 성립합니다. 송풍량 풀이는 float 로 계산한 잔차를 허용치 `tol = 16·eps·(Q_r_int + E_fan_int + c_a·ρ_a·dT_a_int·dV_int)`(float 값. 합이 float64 를 넘으면 세 항에 각각 `16·eps` 를 곱한 뒤 더합니다) 안에 두고, 정확한 잔차는 그 계산의 반올림(운반 열의 곱 셋, `Q_a_int` 와 잔차의 뺄셈)만큼 더 클 수 있어 `t ≤ 1.126·tol + 2⁻¹⁰⁷² W` 입니다(항을 줄여 더한 허용치에서도 같습니다. 난방 `Q_r_int = 1e308` W 의 `tol` 은 7.1e293 W). 팬 전력이 부하보다 작은 냉방에서 `tol/Q_r_int` 는 약 `64·u` = 7.1e-15 입니다(`u = 2⁻⁵³`). 모델 자신의 반올림(입구·사점 켈빈 값, `X_out` 의 두 항과 그 합, 압축기 전력, `X_in` 의 덧셈, 몫)은 이 위에 더해지며, 그 크기는 유도하지 않았고 관측으로만 밝힙니다: 정확한 효율과의 절대 차는 최대 약 `3.73·u` 였습니다. 그래서 저장된 `X_eff` 와 `X_c` 는 실제 `t` 로 계산한 한계를 반올림만큼(관측 최대 약 `2.6·u`) 넘을 수 있고, `t` 를 위 잔차 상한으로 바꿔 계산한 한계는 넘은 운전이 없었습니다. 관측한 `X_eff − 1` 의 최대는 냉방에서 간격 32개로, 비정규수 유량(`T0 = 3e25` °C, `T_a_room = 1e25` °C 에서 `Q_r_int = 2.26e-306` W 는 유량 1.07e-308 m³/s 에 간격 32개, `Q_r_int = 2.5e-307` W 는 유량 7.9e-310 m³/s 에 간격 31개)과 정규수 유량(`T0 = 1.92e28` °C, `T_a_room = 1.77e27` °C, `Q_r_int = 4.23e-308` W 는 유량 1.44e-306 m³/s 에 간격 32개)에서 모두 나왔습니다. 보통 온도의 한 표본은 간격 2개, 난방은 간격 26개였습니다. Carnot COP 가까운 냉방 네 표본과 난방 한 표본, 팬 열이 부하에 가까운 격자에서 받아들인 10,749회가 모두 잔차 상한으로 계산한 이 한계 안이었습니다. `X_eff` 를 1 로 자르지는 않습니다.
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
- 생성할 때 `sim_hours` 뒤의 인자(`gfunc_boundary_condition`, `Q_r_iu`, `T0`, `T_a_room`)는 키워드로 줍니다(예: `GroundSourceHeatPumpEmpirical(sim_hours=24, Q_r_iu=-8000.0, T0=2.0)`). 핀한 TMHP 가 `Q_r_iu` 와 `T0` 앞에 문자열 필드 `gfunc_boundary_condition` 을 넣어서, 예전처럼 위치로 주면 부하가 그 필드로 들어가 `AttributeError` 로 멈춥니다.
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

스칼라 입력은 `system_update()` 시작 때 Python `float` 로 바뀝니다(실수가 아니면 `TypeError`). 그 뒤 모든 스칼라 입력은 유한해야 하고, `E_heater` 와 `dt` 는 양수, `T0`·`T_mr`·`T_init`·`T_a_room` 은 절대영도보다 높아야 합니다(아니면 속성 이름을 담은 `ValueError`; 예전에는 `dt = inf` 가 NaN 시각의 이력을, `T0 = -280` °C 가 음수 엑서지 파괴를 돌려주었습니다). 물성 `c`·`rho`·`k` 와 치수 `D`·`H`·`W` 는 양수, 방사율 `epsilon_hs`·`epsilon_rs` 는 [0, 1] 이어야 하며, 전도도를 유도하기 전에 속성 이름을 담은 `ValueError` 로 거부합니다(예전에는 `k = -0.05` 가 음수 엔트로피 생성을, `D = 0` 이 `ZeroDivisionError` 를, `epsilon_hs = -0.1` 이 `OverflowError` 를 냈고 음의 `rho`·`c` 와 `epsilon_rs = 1.5` 는 성공으로 반환되었습니다). 수지식의 유도량(`C = c·rho`, `A`, `V`, `K_cond = k/(D/2)`, `C·V/dt`, `A·K_cond`)이 유한한 양의 float64 가 아니면 계산 전에 그 유도량과 입력을 담은 `ValueError` 입니다(예전에는 `k = 1e308`, `c = 1e308`, `dt = 5e-324` 가 예외 없이 inf 가 되어 Brent 법이 구간 끝의 NaN 만 알렸습니다). Python 이 inf 대신 예외를 내는 경우도 `ValueError` 입니다. `D = 5e-324` 의 0 나누기는 입력값을 나열하고, 넘치는 4제곱은 그 값의 이름을 밝힙니다: `T0 = 1e100` °C 는 첫 스텝 전의 `Q_rad_rs` 이고, `epsilon_hs = 1e-300` 또는 0 에 `E_heater = 1e84` W 처럼 표면이 6.41e80 K 에 이르는 스텝은 그 스텝의 `Q_rad_hs` 를 inf 인 값처럼 밝힙니다(예전에는 "inputs are beyond what float64 can represent" 만 알렸습니다). 계수는 유한해도 수지의 항은 넘칠 수 있어, 표면 수지를 계산할 때마다(구간 양 끝, 구간을 넓힐 때, Brent 법의 모든 점) 저장 항 `C·V/dt · T_hb`, 전도 항 `A·K_cond · T_hs`, 이 둘과 `E_heater` 의 합, 몸체 온도, 전도 열, 대류 열, 순복사, 잔차를 확인합니다. 처음 유한하지 않은 항이 나오면 스텝, 시험한 표면온도와 그것이 어느 계산이었는지, 항의 이름·인수·입력을 담은 `ValueError` 를 내므로 Brent 법은 NaN 을 받지 않습니다(`dt = 1e-302` s 는 `C·V/dt = 1.56e306` W/K 에 293.15 K, `k = 1e303` W/mK 는 `A·K_cond = 6.4e305` W/K 에 294.15 K 를 곱해 넘치고, `W = 1e306` m·`k = c = 1e-5`·`T_init = T_mr = 100` °C 는 구간 위 끝 374.15 K 의 대류 열이 넘칩니다. 예전에는 모두 Brent 법의 "function value ... is NaN" 만 알렸습니다). 각 스텝 뒤 정상 표면 판정의 수지도 같이 확인합니다. 시각 `(k + 1) * dt` 가 float64 를 넘치는 `dt`(`dt = 1e308` 은 `time = inf` 의 성공이었습니다)는 그 스텝을 계산하기 전에 `ValueError` 입니다. 한 스텝이 저장하는 값(온도, 에너지·엔트로피·엑서지 항, 총 복사 포함)이 모두 유한해야 그 표본을 이력에 넣고, 아니면 스텝, 값의 이름과 식, 그 스텝 끝의 온도를 밝힌 `ValueError` 이며 그 스텝의 표본은 어느 이력에도 들어가지 않습니다(`c = 1e304`, `D = 1` m, `dt = 1e307` s 는 `C·V` 에 온도 변화를 먼저 곱해 `Q_st` 가 inf 였지만 저장 전력은 346.42 W 이고, `W = 2e306` m·`E_heater = 2e306` W·`T_mr = 20` °C·`k = 1e-4` W/mK·`c = 0.01` J/kgK·`dt = 3600` s 는 총 복사 `Q_rad_hs` 가 inf 입니다. 나머지 입력을 기본값으로 두면 `C·V/dt` 가 먼저 넘칩니다. 둘 다 예전에는 이력에 무한대를 담은 성공이었고, 둘째는 `X_eff = nan` 이었습니다). 계산을 마치기 전에 `X_eff` 도 유한해야 합니다. 그래서 표본은 시각까지 스텝이 끝난 뒤 모든 이력에 함께 들어가고, 이력의 길이는 언제나 같습니다. 계산을 시작할 때 이전 계산의 결과(이력, 스텝 값, `X_eff`, 수지 딕셔너리, 유도량)를 모두 지우므로, 실패한 계산에는 이전 계산의 결과도 `X_eff`·수지도 없습니다(예전에는 두 번째 계산이 실패하면 빈 이력 옆에 첫 계산의 `X_eff` 가 남았습니다). 남는 것은 그 계산의 것입니다: 끝난 스텝까지의 이력, 마지막으로 끝난 스텝의 스텝 값과 온도 `T_hb`·`T_hs`·`T_hb_old`·`T_hb_next`(끝난 스텝이 없으면 스텝 값은 없고 `T_hb = T_hs = T_init` 의 K 값), 유도량. 그 가운데 둘은 마지막으로 끝난 스텝의 값이 아닙니다. `h_cp` 는 시도한 스텝의 계수이고(`W = 2.18e305` m, `T0 = −270` °C, `T_mr = T_a_room = T_init = 34` °C, `E_heater = 6e306` W, `c = 0.0437`, `k = 1.06e-3`, `dt = 1` s 에서 다섯째 스텝은 1.8106 W/m²K, 넷째 스텝은 1.7554 W/m²K), 계산 전에 한 번 구하는 방 표면 복사 `Q_rad_rs`·`S_rad_rs` 는 구한 값 그대로입니다(2e306 m 판은 `Q_rad_rs = inf`). 열수지는 매 스텝과 정상 판정 모두 방 표면과의 순복사 `A·ε_hs·ε_rs·σ·(T_mr⁴ − T_hs⁴)` 를 `(T_mr − T_hs)(T_mr + T_hs)(T_mr² + T_hs²)` 꼴로 계산하므로, 온도와 `Q_st`·`Q_cond`·`Q_conv` 는 엑서지 기준온도 `T0` 와 무관합니다(보고하는 총 복사 `Q_rad_rs`·`Q_rad_hs` 와 엔트로피·엑서지 항만 `T0` 에 따릅니다). 예전처럼 `T0` 기준 총 복사 두 항의 차로 풀면 `T0 = 1e6` °C 에서 각 항이 약 9e16 W(float64 간격 16 W)라 다른 수지를 풀었고(표면 344.381 K 대신 344.137 K), 정상 판정이 정확히 0 으로 지워진 채 5.73 W 가 빠졌습니다. 정상상태는 전력으로 판정합니다. 허용치는 `E_heater` 의 비율이라 그 크기가 `dt` 와 무관하고(예전 허용치는 `dt` 에 따라 줄거나 커졌습니다), 스텝의 전력 자체는 `dt` 에 따라 다릅니다(첫 스텝 저장 전력은 `dt = 1` s 에서 954.90 W, 10 s 에서 949.88 W). 한 스텝이 끝났을 때 다음 세 조건을 모두 만족하면 계산을 마칩니다: `|Q_st| ≤ 1e-6 · E_heater`, 몸체 에너지 수지 `|E_heater − Q_st − Q_cond| ≤ 1e-7 · E_heater`, 그 스텝의 표면온도에서 대류계수를 다시 계산한 정상 표면 수지 `|E_heater − A·h(T_hs)·(T_hs − T_a_room) − A·ε_hs·ε_rs·σ·(T_hs⁴ − T_mr⁴)| ≤ 1e-6 · E_heater`(순복사는 위의 인수분해 꼴, 정확한 산술에서는 `Q_rad_rs − Q_rad_hs`). 각 스텝은 이전 표면온도의 대류계수로 풀고(`h_cp` 는 마지막 스텝이 쓴 값), 한 스텝 끝의 `h(T_hs)` 는 다음 스텝이 쓰는 계수입니다. 그래서 셋째 조건이 더하는 상관식 호출은 계산 한 번에 하나, 어느 스텝도 쓰지 않는 마지막 스텝 뒤의 계수뿐입니다(기본값 950 스텝에 951 번; 셋째 조건이 없던 계산은 950 번). TMHP 상관식은 Rayleigh 수 1e9 에서 4.7 % 떨어지므로(기본값에서 표면 315.4739649 K, 3.502 → 3.338 W/m²K, bet-lab/TMHP#343) 다시 계산한 계수가 필요합니다: `E_heater = 398.244777` W 에서는 경계를 넘은 스텝이 이전 계수로 수지를 맞춰 예전 판정을 모두 통과했고, 1196 스텝 만에 정상상태보다 0.319 K 낮은 채 끝나 돌려준 온도에서 입력의 5.86 W(1.47 %)가 표면 손실에서 빠졌습니다. 열용량이 작은 얇은 판(`c = 50`, `D = 0.5` mm)도 긴 `dt` 에서 저장 전력이 작은 채 표면이 움직이는데, 저장 전력만으로는 3~4 스텝 만에 정상상태에서 0.35~1.7 mK 어긋난 채 끝났습니다. 같은 불연속 때문에 정상 표면 손실이 표면온도에 단조롭지 않아, 기본 히터는 입력 약 392.38–398.244 W 에서 경계 양쪽에 약 0.3 K 떨어진 정상상태가 둘이고, 계산은 `T_init` 에서 닿는 쪽을 돌려줍니다(395 W 에서 20 °C 시작은 표면 315.2968 K, 80 °C 시작은 315.6164 K). 정상상태 보장은 잔차 기준입니다: 세 잔차가 허용치 안이라는 것이지, 돌려준 온도가 그 입력의 정상상태라는 뜻은 아닙니다. 불연속 근처에서 두 근 구간 밖으로 잔차 허용치(`1e-6 · E_heater`, 400 W 에서 약 0.4 mW) 정도 벗어난 입력은 정상상태가 없는 가지에서 멈출 수 있고, 그때 몸체는 하나뿐인 정상온도에서 최대 약 0.3 K 떨어집니다: 20 °C 에서 시작한 398.24443 W 는 아래 가지 꼭대기의 손실 398.244380742 W 보다 49 µW 크지만 아래 가지에서 0.319 K 낮게 멈추고, 80 °C 에서 시작한 392.38013 W 는 위 가지 바닥의 손실 392.380184459 W 보다 54 µW 작지만 위 가지에서 0.320 K 높게 멈춥니다. 다른 경계(240 K 복사벽, 표면 276.6965 K)에서는 147.667744 W 와 143.580074 W 가 0.285 K, 0.281 K 떨어집니다. 이는 상관식의 불연속(bet-lab/TMHP#343)에서 오며, 그 이슈가 해결되면 다시 봅니다. 예전의 스텝당 온도 변화율 1e-8 기준은 `dt = 1e-5` s 에서 1000 W 중 955 W 가 저장 중인데도 한 스텝 만에 끝났고, 예전 수지 허용치(`1000·eps` 곱하기 항 크기)는 `C·V/dt` 에 비례해 `dt = 1e-13` s 에서 20.3 MW 가 되어, 몸체 온도가 움직이지 않은 채 955 W 가 빠진 상태를 2 스텝 만에 받아들였습니다. 정상상태에 이르는 스텝 수는 `dt` 에 따라 달라집니다: 10000 스텝 안에 세 조건을 만족하지 못하면 세 잔차를 담은 `RuntimeError` 입니다(기본 히터는 `dt = 0.5` s 에서 이미 그렇고(`C·V/dt` 가 넘칠 만큼 짧은 `dt = 5e-324` s 는 유도량의 `ValueError` 입니다), `dt = 1e-13` s 처럼 float64 가 몸체 온도를 움직이지 못하는 스텝도 몸체 수지가 매 스텝 955 W 어긋난 채 여기에 이릅니다). 전도 열은 몸체 온도를 소거한 꼴 `w·E_heater + C·V/dt·w·(T_hb_old − T_hs)`(`w = A·K_cond/(C·V/dt + A·K_cond)`)로 계산하므로, 몸체 온도의 float64 간격 하나는 저장 전력을 거쳐서만 몸체 수지를 `C·V/dt·ulp(T_hb)` 만큼 움직이고, 이 값은 같은 간격에서 `dt` 가 길수록 줄어듭니다. 예전에는 전도 열을 반올림된 몸체 온도로 `A·K_cond·(T_hb − T_hs)` 라 계산해, `dt` 와 무관한 `A·K_cond·ulp(T_hb)`(기본 몸체 256–512 K 에서 1.8e-9 W)가 18 mW 아래에서 몸체 허용치를 넘었습니다: 1 mW 는 아래 16개 스텝 어디서도 풀리지 않았고, `k = 1.66e18` W/mK(또는 방 표면 −272 °C 에 `k = 1.029e20`)에서는 근을 품은 구간의 양 끝에서 표면 잔차가 모두 음수였습니다. 이 입력들은 이제 풉니다. 그래도 구간 양 끝의 잔차가 모두 음수이면 Brent 법 전에 스텝, 양 끝과 두 잔차를 담은 `ValueError` 를 내고, 근이 없다고 말하지 않습니다. 전도 열의 두 곱은 그 값이 float64 의 가장 작은 값보다 작을 때만 언더플로하도록 계산합니다: `C·V/dt·w` 는 `min(C·V/dt, A·K_cond)·(max(C·V/dt, A·K_cond)/(C·V/dt + A·K_cond))` 이고, `w` 가 가장 작은 정규수보다 작으면 `w·E_heater` 를 `A·K_cond·E_heater/합` 의 정확한 값을 한 번 반올림해 구합니다. `w` 를 먼저 구하면 그것이 언더플로할 때 둘 다 잃었습니다: `dt = 1e-301` s, `k = epsilon_hs = 1e-22` 는 첫 표면을 293.0814 K 대신 288.15 K 에 전도 열 0 으로 저장했고, `w` 가 가장 작은 float64 로 반올림되는 `k = epsilon_hs = 1e-21` 은 0.0115 K 높았습니다. 저장 민감도가 몸체 허용치를 넘는데 몸체 수지가 닫히지 않으면, 메시지가 마지막 몸체 온도에서의 그 값을 알려 주고, 그때 수지가 닫히는지는 반올림에 달렸다고 말하며, 같은 간격에서 그 값이 허용치와 같아지는 `dt` 를 주거나 그 `dt` 가 float64 범위를 넘는다고 말합니다(float64 간격은 몸체 온도가 2의 거듭제곱을 지날 때 절반이나 두 배가 됩니다). 약 2.5e-317 W 아래에서는 몸체 허용치 `1e-7·E_heater` 가 0 으로 반올림되고, 스텝 한도의 `RuntimeError` 가 그 사실을 스텝 수·잔차와 함께 밝히며 `dt` 는 주지 않습니다(예전에는 `E_heater = 1e-318` W 가 그 값으로 나누어 수지 계산의 `ValueError` 가 되었습니다). 이는 진단값이지 판정이 아닙니다. 기본 몸체에서 1e-5 s–1e12 s 의 스텝 16개를 시험하면 1 mW, 3 mW, 10 mW 는 모두 3 s–1e12 s 의 12개에서 풀리고(10 s 에서 2900, 2771, 2629 스텝), 나머지 4개에서는 풀리지 않습니다: 1 s 보다 짧은 1e-5 s, 1e-3 s, 0.1 s 에서는 몸체 수지가 닫히지 않고(저장 민감도가 허용치의 8.9–8.9e5 배), 1 s 에서는 1 mW 의 몸체 수지가 닫히지 않으며(8.9 배) 3 mW 와 10 mW 는 닫히지만(3 배, 0.89 배) 1 s 스텝 10000 개로 정상상태에 이르지 못합니다. 대류계수는 공기 물성 범위가 정해진 TMHP 수직판 상관식에서 옵니다. 그 안에서 실패하거나 계수가 유한한 0 이상의 값이 아니면 스텝 번호, 표면·실내 공기·몸체 온도, 판 높이 `H`, `dt` 를 담은 `ValueError` 입니다. 초기 상태에서 실패하면 스텝 번호는 0 이고, 메시지는 초기 상태라고 밝히며 `T_init` 을 °C 와 K 로 주고, 아직 시간 스텝이 관여하지 않는다고 말합니다(`T_init = 1e6` °C; 보통 온도의 `H = 1e150` m). 스텝을 마친 뒤 실패하면 더 짧은 `dt` 를 권합니다: `epsilon_hs = 0` 이면 표면이 실내 공기 온도에서 시작해 첫 스텝의 지연 계수가 0 이고 표면에서 나가는 열이 없어, 86400 s 한 스텝이 얇은 판(`c = 50` J/kgK, `D = 0.5` mm)을 5.5e5 K 로 올렸고 TMHP 의 복소수 Nusselt 수가 `TypeError` 로 새어 나왔습니다. 더 짧은 `dt` 가 각 스텝을 이전 표면온도 가까이에 둡니다(같은 판이 3600 s 에서는 풀립니다). 기본 판은 `epsilon_hs = 0` 에서 86400 s 한 스텝 뒤 5832 K 에 이르지만 10 스텝 만에 411.98 K 로 풀립니다. 기본값은 950 스텝에 344.412 K 입니다.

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

### 동적 저장 탱크 모델

`ElectricBoiler` (와 `EB_STC_tank`·`EB_STC_preheat`·`EB_PV_ESS`), `GasBoilerTank`, `SolarAssistedGasBoiler` 는 `enex_analysis.dynamic_context` 의 공용 엔진(`StorageTankModel`)을 씁니다.

모델은 설정을 검사하는 동안(`validate_configuration`: 생성할 때와 `analyze_steady`·`analyze_dynamic` 을 부를 때마다)과 동적 실행 동안(실행이 부르는 하위 클래스의 `validate_configuration` 포함), 그 검사나 실행이 부르는 코드(수의 변환, 장치의 메서드·`step`·속성, 경고 필터, CSV 경로, 객체를 놓을 때 도는 코드)가 검사한 것을 바꾸지 못하게 합니다. 그동안 같은 스레드에서 다른 모델을 만들거나 검사·실행하거나, 집열기 어댑터를 검사·배치(`check_ratings`, `bind_clock`)하면 하던 모델의 이름을 담은 `RuntimeError` 입니다. 모델 자신이 하는 어댑터 검사와 새 어댑터를 만들 때 생성자가 하는 검사는 됩니다. 그런 코드는 검사·실행 앞이나 뒤로 옮깁니다. 모델은 검사·동적 실행·`analyze_steady` 를 시작할 때 그 스레드에 잡히고, 그 일이 결과를 낼 때까지 잡혀 있습니다(실행과 `analyze_steady` 는 검사부터). 그동안 다른 스레드는 그 모델을 검사·실행하거나 공개 속성을 넣거나 지울 수 없고(`... in another thread` 를 담은 `RuntimeError`), 다른 스레드가 공개 속성을 넣는 중에는 검사·실행을 시작하지 않습니다(`RuntimeError`). 그래서 검사와 실행 사이에 다른 일이 끼어들지 않습니다. 동적 실행과 `analyze_steady` 의 검사는 모델의 `validate_configuration` 입니다. 하위 클래스가 그 메서드를 고쳐 규칙을 더했으면 실행과 스냅숏에도 그 규칙이 적용되고, 고친 메서드가 기본 검사를 부르지 않으면 실행과 스냅숏이 그 뒤에 기본 검사를 합니다. 고친 메서드가 기본 검사의 오류를 잡아 넘겨도 실행과 스냅숏은 그 오류를 내고 계산하지 않습니다. 기본 검사는 클래스 자신의 것이라, 하위 클래스가 같은 이름의 비공개 메서드를 정의해도 바뀌지 않습니다. 실행과 스냅숏이 모델을 잡고 검사하는 일도 클래스 자신의 것이라, 하위 클래스가 그 이름의 비공개 메서드를 감싸도 모델이 잡힌 채로 남지 않습니다. 기본 검사는 자기를 잡은 모델만 검사하므로, 고친 메서드가 그 차례를 다른 모델의 기본 검사에 넘기면 `RuntimeError` 이고 실행과 스냅숏은 계산하지 않습니다. 실행과 스냅숏 안에서 기본 검사는 모델 자신의 `validate_configuration` 이 부를 때만 그 차례를 받습니다. 고친 메서드가 직접이나 `super()` 로 부르는 경우이고, 부모 클래스의 고친 메서드, `__wrapped__` 를 남기는 데코레이터(`functools.wraps` 로 만든 래퍼, `functools.lru_cache`, `__call__` 을 파이썬 함수로 정의한 래퍼 객체), `functools.partialmethod` 로 묶은 함수, 모델 인스턴스가 직접 들고 있는 함수를 거쳐도 됩니다. 프로파일 훅·콜백이나, 고친 메서드가 부르는 그 밖의 함수(모듈의 도우미 함수, 고친 메서드 안에서 정의한 함수, `__wrapped__` 를 남기지 않는 데코레이터가 감싼 함수)가 기본 검사를 부르면 `RuntimeError` 입니다. 데코레이터와 코드가 같은 함수라도 붙잡은 값이나 받은 래퍼가 다르면(같은 팩토리가 만든 다른 클로저, 같은 래퍼 클래스의 다른 객체) 그 밖의 함수입니다. 파이썬 프레임으로는 도우미 함수와, 고친 메서드가 첫 줄을 실행하기 전이나 다른 것을 부르는 사이에 파이썬이 부른 훅을 가릴 수 없기 때문입니다. 고친 메서드 안에서 정의한 함수도 앞선 호출에서 남겨 두었다가 훅으로 걸 수 있으므로 같습니다. 그래서 고친 메서드가 설정을 읽기 전에 훅이 기본 검사로 수를 float 로 바꿔 놓을 수 없고, 고친 메서드가 기본 검사를 부르지 않으면 실행과 스냅숏이 그 뒤에 합니다. 모델을 잡고 놓을 때는 모델의 코드(속성 조회 `__getattribute__`, 메타클래스의 이름 조회 등)를 부르지 않고 잠금도 쓰지 않습니다. 그래서 그 코드나, 잡고 놓는 사이에 파이썬이 부르는 콜백(가비지 컬렉터가 부르는 종료자, 프로파일 훅, `id` 에 건 감사 훅)이 다른 모델의 설정을 바꾸거나 다른 모델을 검사해도 멈추지 않습니다. 그 일이 다른 스레드를 기다려도 마찬가지입니다. 그런 콜백이 오류를 내도 잡힌 모델이나 넣는 중으로 표시된 설정이 남지 않습니다. 모델을 잡는 도중(다른 스레드가 넣는 중인 설정이 있는지 보기 전)에 그런 콜백이 같은 모델을 검사하면 `RuntimeError` 이고, 실행이나 스냅숏이 할 검사를 대신하지 않습니다. 한 스레드가 모델을 잡는 일과 다른 스레드가 그 모델의 공개 속성을 넣는 일이 동시에 시작하면 적어도 하나는 `RuntimeError` 이고, 둘 다일 수도 있습니다. 같은 모델을 여러 스레드에서 쓰려면 한 스레드의 일이 끝난 뒤 다음 일을 합니다. 잡혀 있는 동안 만든 모델의 복사본(`copy.copy`, `copy.deepcopy`, `pickle` 로 되살린 모델)은 그 일이 성공하든 실패하든 잡혀 있지 않고, 그 밖의 상태는 하위 클래스의 `__slots__` 값까지 그대로 가져갑니다. 같은 스레드에서도 검사·실행·`analyze_steady` 가 시작해서 끝날 때까지는 모델의 공개 속성을 넣거나 지울 수 없습니다. 실행과 `analyze_steady` 에서는 모델을 잡는 순간부터 그러므로, 그 안에서 부르는 하위 클래스의 `validate_configuration` 도 공개 속성을 바꿀 수 없습니다. 그 메서드를 직접 부를 때는 기본 검사가 모델을 잡기 전이라 바꿀 수 있습니다. 그 사이 부른 코드가 그렇게 하면(예: PV 수의 변환이 `eta_inv` 를, 장치의 `step` 이 `heater_capacity` 를 바꿈) 속성 이름과 모델이 하던 일을 담은 `RuntimeError`(`EB_PV_ESS.eta_inv cannot be set while the model checks its configuration` 등)입니다. 나중에 원래 값으로 되돌리려 해도 마찬가지이고, 실패한 실행은 아무것도 내지 않습니다. 검사가 수를 float 로 바꿔 넣으면서 놓은 원래 객체의 종료자(약한 참조 콜백 등)가 설정을 바꾸려 해도 같은 오류로 막힙니다. 종료자의 오류는 파이썬이 보고만 하고 넘기므로 검사는 이어지고, 결과는 검사한 값을 씁니다. 검사는 수의 float 를 속성이나 슬롯에 직접 넣으므로 모델의 코드가 돌지 않습니다. 어디에 넣을지는 파이썬 자체의 클래스 이름공간을 읽어 정하므로, 모델의 클래스나 그 MRO 에 있는 클래스의 이름공간 키가 `str` 그 자체가 아니면(`str` 하위 클래스·정수 포함) `TypeError` 입니다. 검사는 이름공간을 읽을 때 그 키의 코드를 부르지 않습니다. 다만 그 키가 모델이 쓰는 이름(설정, `validate_configuration` 같은 메서드)과 같으면, 검사에 이르기 전에 파이썬 자체의 속성 조회(생성자의 대입, 메서드 호출)가 어느 객체에서나처럼 그 키의 `__eq__` 를 부를 수 있습니다. 하위 클래스가 그 수를 속성(`property`)으로 정의했으면 실행은 그 속성이 주는 값으로 계산하므로, 그런 속성은 Python `float` 를 주어야 합니다. 이미 float 를 주면 검사는 되써 넣지 않으므로 설정자는 검사 중에 돌지 않습니다(예: `heater_capacity` 를 kW 단위 `rated_kW` 에서 계산하는 속성). 다른 형(`int`, NumPy 실수, `float` 하위 클래스)을 주면 검사가 그 float 를 보통 대입처럼 설정자에 넘깁니다(`__set__` 이 정적 메서드나 클래스 메서드여도 됩니다). 설정자는 설정이 얼어 있는 채로 돌므로 값을 비공개 속성에만 보관할 수 있고, 다른 공개 속성에 넣으려 하면 위와 같은 `RuntimeError` 입니다. 그 뒤에도 float 를 주지 않으면 속성 이름을 담은 `TypeError`(`Fixed.heater_capacity is a property that gives 3000 (int) after the check set it to 3000.0` 등)입니다. 속성 이름은 그 문자열 내용으로 가리므로, `str` 하위 클래스의 메서드가 이름을 비공개처럼 보이게 해도 막힙니다. 가스 모델의 `T_tank_w_in_K` 처럼 값을 비공개 속성에 보관하는 설정자는 직접 불러도(`fset`, `__set__`) 같은 규칙으로 막힙니다. 직접 부를 때는 모델 자신을 넘겨야 하고, 약한 참조 프록시를 넘기면 `TypeError` 입니다. 클래스의 기본 검사에 프록시를 넘겨도(`ElectricBoiler.validate_configuration(proxy)`) 그렇습니다. 프록시를 거친 보통 호출과 대입(`proxy.validate_configuration()`, `proxy.analyze_steady(…)`, `proxy.T_tank_w_in_K = …`)은 모델에 닿으므로 됩니다. 클래스의 `analyze_steady`·`analyze_dynamic` 에 프록시를 넘기면(`ElectricBoiler.analyze_steady(proxy, …)`) 프록시가 가리키는 모델을 잡고 검사합니다. 모델의 클래스가 `__sizeof__`·`__reduce_ex__` 를 꺼도, 인스턴스가 공개 메서드를 자기 값으로 덮어도 같습니다. 이때 모델의 검사(`validate_configuration`)는 모델을 잡은 뒤에야 찾으므로, 그것을 찾다 난 오류는 검사의 오류로 나옵니다. 모델이 UV 램프처럼 장치 자체의 수를 저장할 때 한 수의 변환이 그 장치의 다른 수를 바꾸거나 지우면, 바뀐 수의 이름을 담은 `RuntimeError` 이고 아무 수도 저장하지 않습니다. 장치 클래스가 읽을 때마다 계산하는 수(속성)는 다시 읽어도 같은 Python `float`(비트까지 같음)나 같은 `int` 이면 바뀐 것으로 보지 않습니다. 형이 바뀌면(`1.0` 이 `True` 로) 바뀐 것입니다. 어느 쪽이든 결과는 검사하지 않은 값을 쓰지 않습니다. 속성이 가리키는 객체를 제자리에서 바꾸는 것은 막지 않습니다. 수의 변환 안에서 이런 오류가 나면 그 수의 `ValueError` 가 이 오류를 원인(`__cause__`)으로 담고, 장치의 수이면 서브시스템 이름을 붙인 `ValueError` 도 같은 원인을 담습니다. 동적 실행은 결과 네 가지(`pieces`, `time`, `dt`, `w_use_frac`)를 모두 넣은 뒤에야 이전 결과를 놓고(하위 클래스가 결과를 슬롯에 두어도 같습니다), 그때까지 모델을 잡고 있습니다. 그래서 이전 결과를 놓을 때 도는 코드(종료자 등)는 그 모델을 다시 검사·실행할 수 없고, 같은 스레드에서 다른 모델을 검사·실행하거나 집열기 어댑터를 검사·배치할 수도 없으며, 이번 실행의 결과 네 가지를 봅니다.

#### 탱크 모델과 풀이

- 완전혼합 1절점 탱크, 벽은 물 온도와 같습니다. 열용량 `C(L) = C_wall + ρ c V_full L` (벽 열용량은 수위에 비례하지 않음).
- 스텝마다 후진 오일러로 `C(L1) T1 − C(L0) T0 = dt [Q_source + Q_sub + ρ c (V̇_in T_in − V̇_out T1) − UA (T1 − T0_air)]`, `(L1 − L0) V_full = dt (V̇_in − V̇_out)` 를 풉니다(Brent 법). 보충수가 우회 상수보다 차갑지 않고(밸브가 섞을 때) 장치 열이 탱크 온도와 함께 늘지 않으면, 이 수지는 끝 온도에 대해 순증가하므로 근이 많아야 하나입니다(아래 [3방 혼합 밸브](#3방-혼합-밸브)). 수지 전체(모든 장치 열과 보충수 입구 덮어쓰기 포함)가 끝 온도에 대해 연속이고 풀이가 넓혀 잡은 구간 양끝에서 부호가 바뀌면 근이 있습니다. 이것은 근이 있기 위한 충분조건이며, 연속을 미리 요구하거나 검사하지는 않습니다. 장치 열이나 입구 덮어쓰기가 계단처럼 뛰면 0 을 건너뛸 수 있습니다. 그때는 받아들인 끝 온도의 잔차가 허용오차를 넘을 때만 풀이 뒤 잔차 검사가 `RuntimeError` 로 멈춥니다. 1 kW 계단은 멈추지만, 급탕 없고 손실 없는 탱크에서 시작 온도를 지나며 +1e-5 W 에서 −1e-5 W 로 바뀌는 열은 0 을 건너뛰고도 잔차 −0.036028 J(허용오차 0.266 J 안)로 받아들입니다. 풀이는 그 하나의 근을 받고, 근을 고르는 탐색은 없습니다.
- 온도조절기가 스텝 안에서 상한에 닿으면, 수지가 열원에 대해 선형(`r(T, Q) = r(T, 0) − dt Q`)이고 끝 온도에 대해 증가하므로, 상한에서 끝나게 하는 스텝 평균 출력 `Q = r(T_상한, 0)/dt` 가 정격보다 작습니다. 이 값이 0 이하이면 열원 없이도(보충수나 장치의 열로) 상한을 넘는다는 뜻이므로 열원 0 으로 풀고, 끝 온도는 상한 이상입니다. 풀이 뒤 「정격보다 작은 출력」, 「상한에서 `1e-6` K 안(열원 0 이면 상한 이상)」을 검사하고 어기면 `RuntimeError` 입니다. 열원 0 인 스텝은 상한에 닿기 전까지 열원이 돌았을 에너지를 놓치며, 그 양은 0 과 `(다른 열원의 순 열) × dt` 사이입니다(스텝을 줄이면 0 으로 갑니다).
- 풀이 뒤 **스케일하지 않은** 에너지 잔차 [J] 와 질량 잔차 [m³], 수위 범위 `[tank_level_min, 1]` 를 검사하고, 벗어나면 `RuntimeError` 로 멈춥니다. 수위를 풀이 뒤에 잘라내지 않습니다. 결과에는 `r_energy_tank [J]`, `r_mass_tank [m3]`, `solver_converged [-]` 가 남습니다.
- 에너지 허용오차는 `1e-9 C T_시작 + 1e-6` J 이고, 끝 온도는 float64 한 칸 `ulp(T)`(300 K 근처 5.7e-14 K)보다 촘촘히 놓을 수 없습니다. 한 칸에 걸친 수지 변화는 `dt·|dQ/dT|·ulp(T)` 로 어림합니다(열용량 항 `C·ulp(T)` 는 허용오차의 약 2e-7). 램프에서 열은 운전 비율 `f` 와 조이지 않은 열 `Q_un` 의 곱이라 `dQ/dT = f·dQ_un/dT + Q_un·df/dT` 이고, 저장 상한 램프에서 `df/dT = −1/0.05 K`(끓음 램프는 여기에 펌프 뒤 출구의 기울기를 곱함)입니다. 그래서 이 비는 집열 면적과 스텝 길이에 비례하고 탱크 열용량에 반비례합니다. 800 W/m² 에서 푼 온도로 잰 비는 8 m²·20 L·1시간 6.8e-4, 기본 2 m² 집열기·200 L 가 85 °C 램프에서 끝날 때 9.3e-6, 32 m²·2 L·6시간 0.16 입니다. 이 비는 조건수 어림일 뿐 보장이 아닙니다. 장치 열 안의 반올림이 계산된 수지를 도함수보다 크게 움직일 수 있기 때문입니다. 132 m²·2 L·24시간 끓음 램프(시작 96 °C, 저장 상한 98 °C, 끓음 100 °C)는 비가 0.97 이지만, 반올림된 펌프 뒤 출구가 이웃한 탱크 온도 넷에서 −1, +3, −1 ulp 움직여 가운데 한 칸에서 수지가 허용오차의 3.13배 바뀌고, 이분법 구간을 닫은 두 온도가 둘 다 허용오차를 넘습니다. 그래서 받아들이는 기준은 계산된 잔차입니다. 풀이는 닫힌 구간을 보고하기 전에 양 끝에서 바깥으로 float64 온도 16개씩(Brent 끝점에서 1e-7 K 안)을 계산하고, 허용오차 안인 것 가운데 잔차가 가장 작은 것을 받습니다(같으면 구간에 가까운 쪽, 그다음 낮은 온도). 위 끓음 사례는 구간 한 칸 위에서 +7.1e-4 J(허용오차 3.09e-3 J)로 끝납니다. 39 °C 저장 상한의 128 m²·2 L·24시간 한 스텝(비 2.59)은 그런 이웃이 없습니다. 이웃한 두 온도의 잔차가 −3.54e-3 J 와 +3.21e-3 J 로 허용오차 2.61e-3 J 를 양쪽 다 넘고, 바깥으로 갈수록 커집니다. 이런 경우나, 어떤 열 항이 한 온도에서 계단처럼 뛰는데 집열기 미끄럼 몫이 적용되지 않으면(다른 장치의 전환) 실행은 이웃한 두 온도, 각 잔차, 둘 사이 변화와 허용오차의 비, 살핀 이웃 가운데 허용오차를 맞춘 것이 없다는 말을 담은 `RuntimeError`(`tank energy residual … no float64 temperature within 16 steps … cannot be resolved finer than one float64 temperature step …`)로 멈춥니다. 이 때문에 허용오차를 늘리지는 않습니다. 스텝을 줄이거나 집열기에 맞는 크기의 탱크를 쓰면 풀립니다.
- 한 구간 행의 모든 유량·수위·입구 온도·밸브 상태는 같은 풀이 상태(구간 끝 온도)에서 만듭니다. 구간이 하나인 스텝 행도 그렇고, 나뉜 스텝 행은 구간 행을 모은 값입니다(아래 「스텝 안의 부분 구간」). 같은 인스턴스로 다시 실행하면 같은 결과가 나옵니다.
- `dhw_usage_schedule` 은 하루 안의 시각으로 해석되어 매일 반복됩니다. 끝 시각이 시작보다 이르면 자정을 넘는 창입니다(예: `("23:55", "00:05", f)`).
- 시간 일정(급탕 사용 비율, UV 램프 점등, 히터·버너·집열기 운전 창)은 모두 구간별 상수인 `PeriodicSchedule` 로 평가합니다.

#### 스텝 안의 부분 구간

- 스텝 `[t, t+dt)` 안에 어느 일정이든 값이 바뀌는 시각(경계)이 있으면 그 시각들에서 스텝을 **부분 구간**으로 나눕니다. 경계는 급탕 일정, 히터·버너 운전 창, 서브시스템(집열기 운전 창, UV 램프 점등)이 알려 줍니다. 경계 `t` 는 float 비교로 `t0 + BREAKPOINT_TOL_S < t < t1 − BREAKPOINT_TOL_S` (`BREAKPOINT_TOL_S` = `1e-6` s)일 때만 스텝 `[t0, t1)` 을 나누고, 정렬한 경계 가운데 앞서 남긴 경계와의 float 차이가 `1e-6` s 를 넘는 것만 남습니다. 그래서 스텝 양끝에서 정확히 `1e-6` s 떨어진 경계도 스텝을 나누지 않습니다. 각 구간은 중점의 일정 값을 씁니다. 시간 단위 운전 창(히터·버너·집열기 창)은 그 전에 경계를 하나씩 가장 가까운 마이크로초로 반올림합니다(`round(3600 × 시, 6)` s). 예를 들어 자정 뒤 0.4 µs 에 열리는 창은 0 으로 반올림되어 0.6 µs 스텝을 켜고, 0.8 µs 에 열리는 창은 1 µs 로 반올림되어 그 스텝을 켜지 않습니다. 60 s 스텝에서 0–1 µs 창은 닫는 경계가 스텝 시작에서 정확히 1 µs 라 보이지 않고, 0–2 µs 창은 2 µs 구간으로 켜집니다. 2.0000001–2.0000009 s 창은 2.0–2.000001 s 로 반올림되고 그 float 차이가 `1e-6` s 를 넘어 1.00000000014 µs 동안 켜지지만, 1.0000001–1.0000009 s 창은 1.0–1.000001 s 로 반올림되고 그 차이(9.9999999992e-07 s)가 넘지 않아 닫는 경계가 빠지고 스텝은 꺼진 채입니다.
- 각 구간은 위의 후진 오일러 수지를 그 구간 폭 `dt_k` 와 그 구간의 상수 입력으로 풉니다. 온도조절기와 지연 보충은 구간 시작 상태로 정하고, 구간 안에서 상한에 닿아 꺼진 열원은 다음 구간을 꺼진 채로 시작합니다(스텝 사이와 같음). 그래서 급탕이 끝나는 순간 가능해진 보충은 같은 스텝 안에서 시작합니다.
- 경계가 없는 스텝은 구간 하나이고, 예전과 똑같이 스텝 전체를 한 번에 풉니다(일정이 스텝 격자에 맞으면 결과가 비트 단위로 같습니다). 풀이 횟수는 구간 수만큼 늘어납니다.
- 스텝 행은 구간들을 모아 만듭니다. 유량·전력·열·엑서지율·운전 비율은 시간 평균 `Σ x_k dt_k / dt`, 탱크 상태는 첫 구간 시작(`T_tank_w_start`, `tank_level_start`)과 마지막 구간 끝(`T_tank_w`, `tank_level`), 흐름 온도(`T_tank_w_in`, `T_tank_w_out`, `T_mix_w_out`, 집열기 온도)는 그 흐름의 유량 가중 평균, 잔차는 합입니다. 그래서 행의 에너지 수지는 보고된 열들로 닫힙니다. 비율 열(`X_eff_sys`, `cop_grid`, `ex_eff_sys` 등)은 평균한 값에서 다시 계산하고, 배터리 `SOC_ess` 는 스텝 끝 값입니다.
- 나뉜 스텝의 구간 값은 규칙에 따라 읽습니다. 평균·합산·유량 가중 규칙은 그 스텝 구간들의 값과 유량 가중치를 값마다 `float()` 로 한 번씩 읽습니다. 한 유량이 여러 열의 가중치이거나 그 유량 열 자체도 평균되어도 한 번만 읽습니다. 그래서 장치가 `"mean"` 으로 평균하게 한 `object` 열의 Python float·`Fraction`·`Decimal` 과 `Float64` 열도 담긴 수로 읽고, 다른 스텝에 무엇이 있든 같은 값은 같게 읽힙니다. 결측(`None`, `pd.NA`, NaN)은 NaN 입니다(`Float64`·`Int64` 열은 NA 를 이미 NaN 으로 담고 있어 `object` 열도 같게 읽습니다). 유량이 0·음수·결측인 구간은 가중치가 없고, 양수인 유량은 구간 폭과의 곱이 아무리 작아도 가중치가 있으며, 아무것도 흐르지 않은 스텝은 마지막 구간 값을 씁니다. `float()` 가 읽지 못하는 값(수가 아닌 문자열, `10**400` 처럼 float 범위를 넘는 정수, 리스트, 그 밖의 객체, `__float__` 가 예외를 내는 객체)이 있으면 `column 'count [-]' cannot be aggregated by its rule 'mean' in step 1: the piece starting at 600.0 s holds 'oops' (str), which float() cannot read` 처럼 열·규칙·스텝·구간·값을 담은 `ValueError` 로 알립니다(`float()` 가 낸 예외를 원인으로 잇습니다. 예전에는 이름 없는 `TypeError`·`ValueError`·`OverflowError` 였습니다). 열은 순서대로 읽고 유량 가중 열은 값을 가중치보다 먼저 읽으며, 한 열 안에서는 시간 순으로 첫 값을 알립니다. 값과 가중치는 호출한 쪽의 NumPy 오류 설정 그대로 읽으므로, 객체의 `__float__` 가 그 설정에서 낸 NumPy 오류(예: `np.errstate(invalid="raise")` 에서 −1 의 제곱근)도 그 값의 열을 담은 위의 `ValueError` 입니다. 그 열을 먼저 자기 규칙으로 읽든 다른 열의 가중치로 읽든 같습니다. 나뉘지 않은 스텝의 구간 값은 읽지도 계산하지도 않고 그대로 스텝 행이 됩니다. 전력 열을 옮긴 엑서지 열(`X_heater`, `X_uv`, `X_stc_pump`. 아래 [엑서지](#엑서지))도 읽지 않고, 모든 스텝 행에서 집계한 전력 열 값을 그대로 옮겨 받습니다. 다만 평균·합산하는 정수·`bool` 열은 모든 행이 float64 가 되므로 `2**53` 을 넘는 나뉘지 않은 정수는 그 float 값이 되고, `float16`·`float32` 열도 float64 가 되어 집계값이 좁은 형식으로 다시 반올림되지 않습니다.
- 합산은 보통의 float64 산술이고, 시간 평균과 유량 가중 평균도 아래에 적은 스텝을 빼면 그렇습니다. 그래서 유한한 항끼리의 합이나 평균도 float64 끝 근처에서는 넘칠 수 있습니다(장치 둘이 각 1e308 W 를 신고하거나, 300 s 두 구간의 1e306·5e305 W 를 `x_k dt_k` 로 더할 때). 반대 부호의 넘침은 무한대가 아니라 NaN 이 됩니다(300 s 두 구간의 1e306·−1e306 W 는 `x_k dt_k` 가 각각 넘쳐 `inf + −inf`). 그래서 결과 행을 내거나 CSV 를 쓰기 전에 이름이 `[W]` 로 끝나는 열(전력·열·엑서지·파괴와 그 합계. 앞의 공백은 있어도 없어도 됩니다)이 유한한지 봅니다. 호스트 열(서브시스템이 보고하지 않은 열)은 집계 전에 구간 행에서, 집계 뒤에 스텝 행에서 모두 유한해야 합니다. 나뉜 행의 합계는 집계값으로 다시 계산하기 때문입니다. 나뉜 스텝에서 평균·합산·유량 가중으로 계산한 `[W]` 열은 집계가 그 자리에서 봅니다. 그 스텝에서 읽은 구간 값이 모두 유한했는데 결과가 유한하지 않으면 실패입니다. 유량 가중 열은 흐른 구간(유량이 양수인 구간)의 값과 유량만 보고, 아무것도 흐르지 않아 마지막 구간 값을 쓴 스텝은 보지 않습니다. 흐르지 않은 구간의 NaN 은 평균에 들지 않으므로 넘침을 가리지 않고, 무한대 유량은 넘침이 아니라 유한하지 않은 값이라 결과가 NaN 이어도 통과합니다. 또 유량 가중 열은 단위와 관계없이, 흐른 구간의 값과 유량이 모두 유한한데 가중치 `유량 · dt` 의 합이 float 범위를 넘으면 `column 'T_a [°C]' cannot be aggregated by its rule ('flow', 'q [m3/s]') in step 0: the weights 'q [m3/s]' · dt of its finite pieces sum beyond the float range` 같은 `ValueError` 입니다. 그대로 나누면 유한한 분자를 무한대로 나눠 0 이 되기 때문입니다(300 s 두 구간의 0.5 를 4e305 m³/s 로 가중하면 0). 이 판단들은 NumPy 오류 설정과 무관합니다. `np.errstate(all="raise")` 나 경고를 오류로 바꾼 설정에서도 집계 산술은 멈추지 않고, 무한대 유량은 NaN, 넘침은 위의 `ValueError` 입니다. 시간 평균과 유량 가중 평균은 0 이 아닌 인수끼리의 곱이 정규 범위(약 2.2e-308) 아래로 내려가거나 마지막 나눗셈만 float 범위를 넘는 스텝에서, 읽은 float 값을 분수로 정확히 계산한 뒤 한 번 반올림합니다. 그런 스텝은 float64 로 구한 분자 `Σ 값 · 가중치` 와 가중치(`dt`, 또는 `유량 · dt`)의 합이 모두 유한한 스텝(그래서 평균에 드는 값도 모두 유한한 스텝) 가운데 둘입니다. 하나는 0 이 아닌 인수끼리의 곱 `유량 · dt` 나 `값 · 가중치` 가 정규 범위 아래(비정규 수나 0)로 반올림되는 스텝이고, 다른 하나는 분자 `Σ 값 · 가중치` 는 유한한데 마지막 나눗셈만 float 범위를 넘는 스텝입니다. 그래서 양수 유량과 짧은 구간 폭의 곱이 0 으로 반올림되거나 정규 범위 아래에서 자릿수를 잃어도 그 구간은 제 가중치로 평균에 듭니다(0.25 s 구간의 5e-324 m³/s 옆에 흐르지 않은 구간이 있으면 마지막 구간 값이 아니라 그 구간의 값. 그 구간의 값이 1e308 W 이고 옆 구간에 0 W 가 0.001 m³/s 로 흐르면 평균은 2.06e-16 W, 1e308 W 대신 무한대면 무한대입니다. 예전에는 차례로 마지막 구간 값, 0 W, 0 W 였습니다). 곱이 정규 범위 아래로 내려가는 아주 작은 값도 잃지 않습니다(300 s 두 구간의 1e-200 W 를 1e-200 m³/s 로 가중하면 1e-200 W, 5e-324 W 둘은 5e-324 W. 예전에는 모두 0 W 였습니다). 나눗셈만 넘치는 평균은 유한합니다(100 s·500 s 두 구간의 가장 큰 float 를 0.001 m³/s 로 가중하면 가장 큰 float. 예전에는 무한대였고, `[W]` 열이면 아래의 `ValueError` 였습니다). 나머지 스텝은 예전과 같은 float64 산술입니다. 그래서 같은 값을 읽어 같은 구간이 같은 가중치로 평균에 들고 열이 float64 이면, 평균이 반올림까지 비트 단위로 같습니다(앞에 적은 대로 음수·결측 유량의 구간은 이제 평균에 들지 않고, 가중치가 0 으로 반올림되는 양수 유량의 구간은 이제 듭니다). 정규수 곱이 서로 지워져 분자만 정규 범위 아래로 내려가거나 몫만 정규 범위 아래인 스텝도 그렇습니다(300 s 두 구간의 1e-308·−9.999999999999984e-309 W 는 정확한 값 1e-323 W 가 아니라 5e-324 W). 평균에 드는 NaN·무한대 값이 있거나 곱이나 그 합이 float 범위를 넘는 스텝도 다시 계산하지 않으므로, 위의 판단(`[W]` 열의 넘침, 가중치 합의 `ValueError`)은 그대로입니다. 무한대 값은 가중치가 0 으로 반올림되어도 제 부호의 무한대로 분자에 듭니다. 평균에 드는 값에 NaN 이 있으면 평균은 NaN 입니다. NaN 이 없으면, 분자는 평균에 드는 항을 구간 순서대로 더하므로 그 누적에서 두 부호의 무한대가 만나면 `∞ − ∞` 라 NaN 이고, 만나지 않으면 평균은 그 무한대입니다(가중치 합이 float 범위를 넘으면 `∞ / ∞` 라 NaN). 두 부호가 만나는 것은 반대 부호의 무한대 값이나 혼자 넘치는 반대 부호의 곱이 함께 들 때와, 반대 부호의 유한한 곱이 무한대 값보다 먼저 더해져 그 합이 이미 넘쳤을 때입니다. 무한대 값이 먼저 더해지면 뒤의 유한한 곱은 합을 넘치게 하지 못합니다. 0.25·599.75 s 두 구간의 ∞·1e306 W 를 5e-324·1 m³/s 로 가중하면 ∞, ∞·−1e306 W 는 둘째 구간의 곱만으로 넘쳐 NaN 입니다(예전에는 첫 구간을 빼고 둘째 구간의 넘침만 남아 각각 ∞, −∞ 였습니다). 300 s 두 구간의 ∞·−1e306 W 를 1e-320·1 m³/s 로 가중해도 NaN 입니다. 0.25·299.75·300 s 세 구간의 ∞·−4e305·−4e305 W 를 5e-324·1·1 m³/s 로 가중하면 ∞ 이지만, 같은 구간을 거꾸로 둔 300·299.75·0.25 s 의 −4e305·−4e305·∞ W 는 NaN 입니다. 200 s 세 구간의 시간 평균도 ∞·−7.5e305·−7.5e305 W 는 ∞, −7.5e305·−7.5e305·∞ W 는 NaN 입니다. 이 판단은 집계가 이미 읽은 값으로 하고, 값을 다시 읽지 않습니다. 서브시스템이 스스로 보고한 결과·엑서지 열과 그 서브시스템의 전력을 옮긴 엑서지 열(`X_uv` 등)은 그 장치의 보고이므로 구간 행에서도 스텝 행에서도 보지 않습니다. 나뉘지 않은 스텝과 값을 옮기기만 하는 규칙(`"first"`, `"last"` 등)은 구간 값 그대로라 넘칠 수 없어 읽지 않고, 규칙이 `"ratio"` 인 열은 나뉜 행에서 NaN 이라 보지 않습니다. 이름이 문자열이 아닌 열도 보지 않습니다. 어기면 `result column 'X_tot [W]' is inf in step 0: the time average of its finite pieces exceeds the float range` 처럼 열 이름과 스텝을 담은 `ValueError` 이고, 실패한 실행처럼 `pieces` 와 CSV 를 내지 않습니다. 정의되지 않을 때 NaN 인 열은 단위가 `[W]` 가 아니어서 이 검사에 들지 않습니다. 급탕이 없을 때의 `T_mix_w_out [°C]`, 집열기가 쉴 때의 집열기 온도(`T_stc`, `T_stc_w_in`, `T_stc_w_out`, `T_stc_pump_w_out` [°C]), 분모가 0 인 효율(`X_eff_sys`, `cop_grid`, `ex_eff_sys` [-])이 그렇습니다.
- `n_pieces [-]` 열이 구간 수를 알려 줍니다. `model.pieces` 는 읽기 전용 진단 자료입니다. 마지막으로 성공한 실행의 구간 행(열 `step [-]` 로 스텝 번호 표시)을 복사해, 실행 전체가 성공한 뒤에만 넣습니다. 실패한 실행은 이전 `pieces`·`time`·`dt`·`w_use_frac` 을 그대로 둡니다. `result_save_csv_path` 의 CSV 저장도 실행의 일부라, 저장이 실패하면 실행이 실패한 것으로 다룹니다. 저장은 그 경로에 `pandas.DataFrame.to_csv` 를 그대로 부릅니다. 그래서 기존 파일을 비우고 그 자리에 쓰며, 쓰는 도중 실패하면(디스크 부족 등) 그때까지 쓴 내용이 파일에 남습니다. 이 값을 고쳐도 다음 결과는 바뀌지 않으며, 다시 입력으로 받는 함수도 없습니다.

#### 보충 정책

| `tank_always_full` | `prevent_simultaneous_flow` | 동작 |
|---|---|---|
| `True` | `False` (기본) | 같은 스텝에서 보충 = 유출, 수위 1 유지 (`tank_level_init` 은 1 이어야 함) |
| `True` | `True` | 급탕 중에는 보충 없음; 급탕이 없을 때 `min(dV_tank_w_in_refill, 부족 부피/dt)` 로 가득 찰 때까지 (부분 보충) |
| `False` | 둘 다 | 수위가 `tank_level_lower_bound` 이하가 되면 `tank_level_upper_bound` 까지 `min(rate, 부족 부피/dt + 같은 구간의 유출)` 로 보충. 급탕 중에도 보충하면(`False`) 그 구간에 빠져나가는 물만큼 더 넣어 구간 끝 수위가 정확히 상한에서 멈춥니다; `True` 면 급탕 중 보충 중지 |

모든 모드에서 유출은 `tank_level_min` 위의 물로 제한됩니다. 공급하지 못한 급탕은 `dV_mix_w_out_unmet [m3/s]` (요청 `dV_mix_w_out_req` − 공급 `dV_mix_w_out`)와 `Q_mix_w_out_unmet [W]` (상수 기준 목표 급탕 열 − 실제 공급 열)로 보고합니다. 탱크 온도가 목표보다 낮아 생기는 온도 부족도 `Q_mix_w_out_unmet` 에 들어갑니다.

#### 서브시스템 결합 계약

`step(ctx, ctrl, dt, T_tank_w_in_K)` 는 부분 구간마다 한 번(`dt` 는 구간 폭), `assemble_results` 는 그 구간의 풀이 뒤 한 번, `calc_exergy` 는 실행 안에서 그 실행의 구간 행 전체에 한 번 호출됩니다. 장치는 모든 구간에서 같은 결과 열을 내야 하고(내장 집열기·UV 램프는 선언한 열 그대로), `calc_exergy` 는 그 실행에서 보고된 열만 읽을 수 있으며, `aggregation` 의 유량 가중 `("flow", 열)` 도 보고된 열이어야 합니다. 어기면 장치 이름과 열 이름을 담은 `ValueError` 입니다. 가중치가 리스트·사전·집합이나 해시할 수 없는 문자열처럼 열 이름이 될 수 없는 값이면, 보고된 열과 같은 문자열이거나 같은 원소의 `frozenset` 열이 보고되어 있어도 `... by 'X_uv [W]', which cannot name a column: it cannot be hashed` 처럼 그 까닭을 담습니다. 집계 규칙을 검사하거나 구간 값을 집계하다 난 오류에서는, 가중치나 열 이름을 `repr` 로 나타낼 수 없으면(`__repr__` 이 실패하거나 너무 긴 정수를 담으면) `<list object that cannot be displayed>` 처럼 형식 이름으로 적고 나머지 내용은 그대로 담습니다. 규칙 검사의 오류는 장치·열·까닭을 담고, 구간 값을 집계하다 난 오류는 장치 이름 없이 열·규칙(또는 가중하는 열)·스텝과 까닭(읽지 못한 구간의 시작 시각과 값 등)을 담습니다. 나타낼 수 없어도 열 이름으로 쓸 수 있는 가중치는 그대로 씁니다. 그 장치가 보고하지 않은 열의 규칙은 쓰이지 않으므로 가중치가 무엇이든 보지도 비교하지도 않습니다. 서브시스템은 `breakpoints(t0, t1)` 로 자기 일정의 경계를, `aggregation` 으로 자기 열을 스텝 행에 모으는 규칙(기본은 시간 평균)을 줄 수 있습니다. `aggregation` 은 그 서브시스템이 내는 열에만 줄 수 있습니다. 호스트 열이나 다른 서브시스템의 열에 규칙을 주거나, 두 서브시스템이 같은 열에 규칙을 주면 `ValueError` 입니다. `step` 의 반환값:
- `Q_contribution` — 탱크 물로 들어가는 열 [W] (수 또는 `f(T_tank_K, dV_tank_w_in)`), 에너지 수지에 한 번 들어갑니다. 탱크 온도가 오를 때 늘면 안 됩니다(스텝 수지의 근이 많아야 하나라는 조건). 이 열을 포함한 수지 전체(다른 장치의 열과 입구 덮어쓰기도 포함)가 탱크 온도에 대해 연속이고 구간 양끝에서 부호를 바꾸면 근이 있습니다(충분조건). 연속은 요구하지 않으며, 계단은 위 [탱크 모델과 풀이](#탱크-모델과-풀이)처럼 잔차가 허용오차를 넘을 때만 멈춥니다. 두 조건 모두 미리 검사하지 않습니다. UV 램프(일정 출력)는 둘 다 만족합니다. 탱크 순환 집열기는 탱크가 데워질수록 열이 줄어 첫 조건을 만족하고, 이득이 양수인 동안(저장 한계·끓음 경사 포함) 연속이지만, 이득이 0 이 되는 탱크 온도에서 펌프 열만큼 계단으로 줄어듭니다. 그 계단에서 근이 없으면 집열기의 `"slide"` 로 수지를 닫습니다(아래 태양열 절). 값(함수면 그 결과)은 유한한 실수여야 하고, 풀이가 평가할 때마다 봅니다. 문자열·`bool`·`None`·복소수·`np.timedelta64`·NaN·무한대면 장치 이름과 항 이름을 담은 `ValueError`(`subsystem 'load' returned Q_contribution = ...; it must be a finite real number`)로 멈추고 결과를 내지 않습니다(예전에는 `np.timedelta64(3000, 'ns')` 가 3,000 W 로 더해졌고, NaN·무한대 전력이 `solver_converged=True` 인 행으로 나왔습니다).
- `E_subsystem` — 구입 전력 [W] (수 또는 `f(T_tank_K, dV_tank_w_in)`, 예: 보충 유량에 따라 운전 시간이 달라지는 예열 펌프). `E_tot`·`X_tot` 에 한 번 들어갑니다(탱크 에너지 수지에는 직접 들어가지 않음). `Q_contribution` 과 같이 유한한 실수인지 봅니다.
- `T_tank_w_in_override_K` — 보충수 입구 온도(수 또는 함수, 예: 상수 예열). 서브시스템은 모두 같은 상수 온도를 받으므로, 한 구간에서 이 값을 `None` 이 아닌 값으로 돌려주는 서브시스템은 하나뿐이어야 합니다. 둘 이상이면 그 구간에서 `ValueError` 입니다(마지막 값만 남아 다른 장치의 열이 탱크 수지에서 빠지기 때문). 서로 다른 구간에서 번갈아 쓰는 것은 괜찮습니다. 밸브가 섞을 수 있으면 이 값도 우회 상수보다 차가우면 안 됩니다. 풀이가 평가하는 모든 탱크 온도(구간을 넓혀 잡는 점 포함)에서 그렇습니다. 풀이가 평가하는 값마다 보고(유한한 실수이고 0 K 초과인지, 그리고 이 조건), 어기면 장치 이름을 담은 `ValueError` 입니다. 또 `Q_contribution` 처럼, 이 값이 우회 상수 위로 더하는 열 `ρc · dV_tank_w_in · (T_in − T_sup)` 가 탱크 온도가 오를 때 늘면 안 됩니다. 늘면 수지가 내려가는 구간이 생겨 근이 여럿일 수 있습니다(`T_sup + 2·max(0, T_tank − T_sup)` 를 돌려주는 함수는 `tests/test_tank_review_r6.py` 의 설정에서 근이 10.579358 °C 와 121.677915 °C 둘입니다). 이 조건은 검사하지 않습니다. 상수 예열 집열기는 두 조건을 모두 만족합니다. 상수를 데울 때만 돌고, 출구 온도가 탱크 온도와 무관하며, 보충 유량이 늘 때 열이 줄지 않고, 그 유량은 탱크가 데워질수록 늘지 않습니다.
`calc_exergy` 는 `SubsystemExergy(columns, Xc, X_tot_add=0, X_in_tank_add=0, X_out_tank_add=0)` 을 돌려줍니다. `Xc` 는 그 장치 자신의 엑서지 파괴 [W] 로, 기본값이 없어 빠뜨리면 만들 때 `TypeError` 입니다(항이 조용히 빠지지 않게). 구간 행과 같은 인덱스의 실수 Series 또는 실수(불리언과 NumPy 시간 간격 `np.timedelta64` 는 실수가 아닙니다)이고, 호스트가 실행마다 검사합니다. 불리언·복소수·날짜·시간 간격·object·category 형의 Series 는 변환하기 전에 거부합니다(변환하면 `complex(1, NaN)` 이 1 W, 시각이 1,767,225,600 W 가 되기 때문). 모양(인덱스)이 다르거나, 유한하지 않거나, `−DESTRUCTION_TOL_W` (`1e-6 W`)보다 작으면 그 장치 이름을 담은 `ValueError` 입니다. 허용오차는 다섯째 검토의 573 실행, 27,746 행에서 잰 가장 낮은 파괴 −1.968e-11 W(킬로와트 항 수지의 반올림)에 다섯 자릿수 여유를 둔 값입니다. 시스템 파괴 합을 내는 모델은 이 값을 구간마다 한 번만 더합니다(`EB_PV_ESS` 의 `Xc_sub`). 내장 집열기는 `Xc_stc` 를 `Xc` 로 선언합니다. 장부 항 `X_tot_add`·`X_in_tank_add`·`X_out_tank_add` 는 부호가 있어도 되지만(장치가 엑서지를 돌려줄 수 있음), `Xc` 와 같은 형 검사를 받고 유한해야 합니다. 어기면 더하기 전에 `subsystem 'meter' declares its X_tot_add ...` 처럼 장치와 항 이름을 담은 `ValueError` 입니다(예전에는 NaN 장부 항이 `X_tot`·`Xc_tank` 를 NaN 으로 만든 채 수렴한 결과로 나왔습니다). `breakpoints` 는 시각의 모음(리스트 등)을 돌려줘야 하고(`None`·수 하나·문자열이면 `subsystem 'clock' returned breakpoints = ...`), 각 시각도 유한한 실수여야 하며, 아니면 `subsystem 'clock' returned a breakpoint ...` 입니다. 장치가 돌려주는 열·전력·장부 항·시각에서 float 범위를 넘는 정수(`10**400`)도 유한하지 않은 값으로 다룹니다.
`calc_exergy` 가 없거나 `None` 을 돌려주는 서브시스템은 탱크 안에서 소산되는 전기 부하로 봅니다(열 = 전력이어야 함). TMHP `UVLamp` 는 `UVLampAdapter` 로 감싸 점등·소등 시각에서 스텝을 나누고, 구간마다 그 구간의 전력을 씁니다. TMHP 와 같이 전력 `E_uv` 는 `E_tot`·`X_tot` 에 들어가고, 그 가운데 `heat_to_water_fraction`(TMHP 기본값 0.9, 안정기가 탱크 밖에 있음)만 탱크 물을 데웁니다(`Q_uv_tank [W]`, `Q_sub_<이름> [W]`). 나머지 `(1 − fraction)·E_uv` 는 탱크 경계 밖으로 나가며, 그 엑서지는 램프의 파괴 `Xc_uv [W]` 로 셉니다(탱크로 들어가는 몫의 열 변환은 히터처럼 `Xc_tank` 에 듭니다). 출력이 0 W 인 램프도 `E_uv [W]`·`Q_uv_tank [W]` 열을 0 으로 냅니다. `tmhp.subsystems.UVLamp` 로 가져온 램프도 `enex_analysis.tmhp.subsystems.UVLamp` 와 같은 클래스라 같은 어댑터로 감쌉니다. 결과 열: `Q_sub_tank [W]`, `E_sub [W]`, `Q_sub_<이름> [W]`, `E_sub_<이름> [W]`. 서브시스템 결과 열이나 엑서지 열이 호스트 모델이 쓰는 열(공통 결과·엑서지 열, 열원·모델 열)과 같거나, 두 서브시스템이 같은 열을 내면(서로 다른 스텝에서 내더라도) 실행 중 `ValueError` 입니다. 엑서지 열이 어느 서브시스템의 결과 열(`assemble_results`)과 같아도 덮어쓰지 않고 `ValueError` 입니다.

집열기(`SolarThermalCollector`)는 `tank_circuit` 또는 `mains_preheat` 어댑터로 감쌉니다. 운전 창(`schedule`) 경계는 스텝을 나누므로 창 밖 구간에서는 돌지 않습니다. 탱크 루프는 구간 시작의 탱크 온도와 앞 구간이 남긴 제어기 상태로 운전을 정하고(실행은 펌프 정지에서 시작), `mains_preheat` 는 펌프 없이 보충 유량으로 흐르며 구간 시작의 탱크가 정하는 보충 유량으로 들어갈지를 정합니다(위 `EB_STC_preheat`). 그 유량은 호스트가 `ControlState.dV_tank_w_in_start` 로 넘기고, 풀이의 수지와 같은 식(`enex_analysis.dynamic_context.makeup_flow_at`)으로 구합니다. 쉬는 집열기는 열·유량 0, 온도 NaN 으로 보고합니다.

#### 태양 시계와 집열기 보호

집열기나 PV 배열을 계산하는 모든 모델은 두 입력에서 태양 위치를 구합니다. `site` 는 `enex_analysis.solar_site.Site(latitude, longitude, utc_offset_h)` (북위 [°], 동경 [°], UTC 와의 시차 [h])이고, `start_time` 은 시뮬레이션 0 초의 현지 표준시(`"2026-06-01 00:00"` 같은 날짜·시각 문자열, `datetime.datetime`·`datetime.date`·`numpy.datetime64`·`pandas.Timestamp`. 수는 Python·NumPy 어느 쪽이든 1970 년 뒤의 나노초로 읽히지 않게 `ValueError` 입니다)입니다. `numpy.datetime64` 는 `15m` 같은 배수 단위를 포함해 어느 단위든 그 시각 그대로 읽습니다(pandas 는 배수 단위를 거부하고, 모델은 그 값을 정확히 담는 가장 고운 해상도로 읽습니다. 그래서 나노초 범위 밖인 `1000ns` 의 `2262-04-12` 는 마이크로초로 읽습니다). 문자열은 pandas 가 짐작하게 두지 않고 이 패키지의 문법으로 읽으며, 아래 꼴만 받습니다(`enex_analysis.solar_site.START_TIME_FORMS`).

- 날짜: `YYYY-MM-DD`·`YYYYMMDD`·`YYYY/MM/DD`·`YYYY.MM.DD`·`D.M.YYYY`(일과 월은 한두 자리)·`21 Jun 2026`·`21-Jun-2026`·`June 21, 2026`. 연도는 네 자리이고, 월 이름은 영어(전체 또는 세 글자, 대소문자 무관)이며, 일에는 `21st` 같은 서수 접미사를, 앞에는 그 날짜와 맞는 요일을 붙일 수 있습니다. `YYYY`·`YYYY-MM` 만 단독으로 쓰면 그 해·그 달의 첫날입니다(`"2026-06"` 은 2026-06-01).
- 시각(선택, 날짜 앞이나 뒤에 공백·`, ` 로 잇고, 없으면 00:00): 24시간 `HH:MM[:SS[.f]]`·`HHMM[SS[.f]]`(소수 `f` 는 `.` 또는 `,` 뒤 1~9 자리) 또는 12시간 `h[:MM[:SS]] AM`/`PM`. `T` 는 ISO 날짜(`YYYY-MM-DD`·`YYYYMMDD`)와 24시간 시각 사이에만 씁니다.
- 시간대(선택, 시각 바로 뒤): `Z`·`UTC`·`GMT`(대소문자 무관) 또는 부호 있는 시차 `±HH:MM`·`±HHMM`·`±HH`.

그 밖의 문자열은 값과 받는 꼴을 담은 `ValueError` 입니다. 까닭은 확실할 때만 붙입니다. 빈 문자열, 꼴에는 맞지만 값이 맞지 않는 문자열(달력에 없는 날짜, 0–23(12시간제는 1–12)을 벗어난 시나 0–59 를 벗어난 분·초(어느 것인지 밝힘), 아홉 자리를 넘는 소수, 0–23 을 벗어난 시차의 시나 0–59 를 벗어난 시차의 분, 날짜와 맞지 않는 요일·서수 접미사, 1677–2262 밖의 나노초), 그리고 받는 꼴에서 한 부분만 바꾼 흔한 실수 네 가지가 문자열 전체를 이룰 때입니다. 네 가지는 연도가 앞이 아닌 빗금 날짜(`06/21/2026`, 시각·시간대가 붙어도 같음), 날짜 없이 쌍점이나 AM/PM 으로 쓴 시각(`"00:00"`), 시각 없이 날짜 뒤에 붙은 시간대(`"2026-06-21 -03:00"`), 날짜와 시각 뒤에 `Z`·`UTC`·`GMT` 와 시차를 함께 붙인 시간대(`"2026-06-21 00:00 UTC+03:00"`, 부호가 모호함)입니다. 그 밖의 거부된 문자열에는 받는 꼴만 보입니다.

집열기와 PV 배열은 TMHP 기본 시계로 둡니다. 장치 자신의 `start_time` 은 TMHP 가 장치를 만들 때 pandas 로 읽으므로, 거기 준 배수 단위는 TMHP 의 오류입니다. 모델의 `start_time` 은 어느 단위든 받습니다. `start_time` 은 현지 표준시 자정(`utc_offset_h` 에서 00:00:00)이어야 합니다. 다른 시각이면 `start_time` 과 그 값, 까닭을 담은 `ValueError` 입니다(`enex_analysis.solar_site.local_midnight` 한 곳에서 보고, `calc_stc_performance` 를 포함해 `start_time` 을 받는 모든 곳이 이 규칙을 씁니다). 시간대가 붙은 값은 연중 일수를 셀 때처럼 UTC 로 바꾼 뒤 `utc_offset_h` 를 더한 표준시로 읽습니다. 그래서 `"2026-05-31 15:00+00:00"` 은 UTC+9 의 자정이고, 서머타임 00:00(`+02:00`, 표준시 UTC+1)은 표준시 23:00 이라 거부합니다. 집열기·PV 가 없는 모델에 준 `start_time` 도 생성 때와 실행마다 같은 규칙으로 봅니다. `site` 가 없으면 시간대 없는 값은 그대로 현지 표준시로 읽고, 시간대가 붙은 값은 읽을 시차가 없으므로 `ValueError` 입니다. 기본값은 없습니다. `EB_STC_tank`·`EB_STC_preheat`·`EB_PV_ESS` 는 둘을 필수 키워드로 받으므로, 빠뜨리면 파이썬의 `TypeError` 입니다(`EB_PV_ESS` 에 집열기 서브시스템을 붙여도 같음). 이 셋에 `None` 을 넘기면 생성 때 `MissingSolarClockError`(`TypeError` 의 하위 클래스, 빠진 이름을 담음)입니다. 집열기가 있는 그 밖의 모델, 곧 집열기를 붙인 `GasBoilerTank`·`SolarAssistedGasBoiler` 와 시계 키워드가 선택인 모델(`ElectricBoiler` 등)에 집열기 서브시스템을 붙인 경우도 하나라도 빠지면 같습니다. 준 값은 그보다 먼저 봅니다. `None` 이 아닌데 `Site` 가 아닌 `site` 는 `TypeError` 이고, 현지 표준시 자정이 아닌 `start_time` 과 `site` 없이 준 시간대 붙은 `start_time`(현지 표준시를 읽을 시차가 없음)은 `ValueError` 입니다. 집열기·PV 가 없는 모델에는 필요 없습니다. 장치 자신의 `latitude`·`longitude`·`utc_offset_h`·`start_time` 이 모델 값과 다르게 설정돼 있으면 덮어쓰지 않고 그 이름을 담은 `ValueError` 입니다. 장치는 TMHP 기본값으로 두고 위치는 모델에 한 번만 줍니다. 모델은 실행마다 장치를 그 위치에 놓은 사본으로 계산하고, 장치 자체는 바꾸지 않습니다.

스케줄(일사, 급탕, 운전 창)은 TMHP 처럼(`t % 86400`) 0 초를 현지 자정으로 보고 하루의 시각을 셉니다. 태양은 `start_time` 에서 놓으므로 둘이 맞으려면 `start_time` 이 자정이어야 합니다. 다른 시각에 시작하려는 실행은 자정에 시작하고 스케줄을 그만큼 옮깁니다. `I_DN_schedule` 은 법선면 직달, `I_dH_schedule` 은 수평면 확산 일사이고, 둘 다 스텝 동안의 평균값이라 스텝 전체의 태양 위치로 집열기·배열 면에 한 번 옮깁니다(TMHP `plane_irradiance`: 스텝을 `min(12, ⌈dt / 600 s⌉)` 개로 나눈 표본의 가운데 시각 가운데 해가 뜬 표본의 평균. 2 시간까지는 표본 간격이 10 분 이하이고, 더 긴 스텝은 12 개로 고정되어 24 시간 스텝은 120 분 간격입니다). 스케줄이 스텝을 구간으로 나눠도 모든 구간이 그 스텝의 값을 씁니다. 스텝 내내 태양이 지평선 아래인데 직달이 1 W/m² 를 넘으면 TMHP 규칙대로 직달을 버리고, 버린 스텝 수(구간 수와 관계없이 스텝마다 한 번)와 첫 스텝의 시작 시각을 담은 `BeamBelowHorizonWarning` 을 한 번 냅니다. 이 경고는 결과·CSV 를 내기 전에 실행 안에서 내므로, 경고를 오류로 바꾸면 실패한 실행처럼 앞 실행의 결과와 상태가 그대로 남습니다. 대개 site·시간대·start_time 이 기상 자료와 맞지 않는다는 뜻입니다.

보호와 제어는 TMHP 집열기 필드이고 모든 구간에서 작동합니다.

| 필드(기본) | 탱크 루프 | 상수 예열 | 결과 열 |
|---|---|---|---|
| `dT_stc_on` (6 K), `dT_stc_off` (2 K) | 정지한 펌프는 쉬는 집열기가 탱크보다 `dT_stc_on` 높고 운전 출구가 `dT_stc_off` 높을 때 켜지고, 도는 펌프는 출구가 `dT_stc_off` 높은 동안 계속 돕니다(래치). 모은 열이 펌프 전력보다 커야 합니다 | 쓰지 않음(기본값이 아니면 `ValueError`) | `stc_active` |
| `T_stc_tank_max` (85 °C) | 탱크가 0.1 K 안이면 켜지지 않고, 한 번 닿으면 2 K 아래로 식을 때까지 다시 켜지지 않으며, 도는 루프는 스텝 안에서 그 온도에서 멈춥니다 | 구간 시작의 보충 유량에서 출구가 넘을 것이면 넣지 않고, 넣은 뒤 풀린 유량에서 넘으면 구간 나머지 동안 우회(비율 < 1) | `stc_limit_hold` |
| `T_stc_boil` (100 °C) | 출구가 넘을 것이면 켜지지 않고, 도는 루프는 멈춥니다 | 같음 | `stc_boil_protected` |
| `T_stc_freeze` (4 °C, `None` 이면 끔) | 쉬는 집열기가 그보다 차가우면 흐름 없음(배수식 동결 보호) | 같음 | `stc_freeze_protected` |
| `T_stc_lockout` (130 °C, `None` 이면 끔) | 보호(저장 한계·끓음)나 닫힌 운전 창으로 멈춘 집열기가 그 온도 이상에서 정체하면, 10 K 아래로 식을 때까지 잠급니다 | 쓰지 않음(기본값이 아니면 `ValueError`) | `stc_stagnation_lockout` |
| `E_stc_pump` (50 W), `dV_stc_w` (`None`) | 펌프 전력과 루프 유량 | 쓰지 않음: 펌프가 없고 유량은 보충 유량(기본값이 아니면 `ValueError`) | `E_stc_pump`, `dV_stc` |

도는 구간 안에서 탱크 루프의 열과 운전 비율은 TMHP `_tank_loop_heat` 를 끝 탱크 온도에서 따릅니다. 집열기 이득 `G (T_out − T_tank)`(펌프 앞 집열기 출구 `T_out`)이 0 이하이면 운전 비율이 0 이고, 아니면 저장 한계 비율과 끓음 비율 가운데 작은 쪽입니다. 저장 한계 비율은 끝 탱크 온도가 `T_stc_tank_max` 를, 끓음 비율은 펌프 뒤 출구 `T_stc_pump_w_out = T_out + E_stc_pump / G` 가 `T_stc_boil` 을 지나며 0.05 K 에 걸쳐 1 에서 0 으로 줄고(TMHP 의 경사, TMHP 도 끓음에 펌프 뒤 출구를 씁니다), 탱크로 가는 열은 `비율 × (이득 + E_stc_pump)`, 펌프 전력은 `비율 × E_stc_pump` 입니다. 운전 비율이 1 일 때만 다음 구간이 펌프가 도는 상태에서 시작합니다. **enex 가 TMHP 와 다른 곳은 하나입니다.** TMHP 와 enex 모두 끝 온도를 음해법(후진 오일러)으로 풀고, 시도하는 탱크 온도마다 이 열을 계산합니다(TMHP `STCTankLoop._build_residual_fn`). 두 경사는 탱크 온도에 대해 연속이라 그 위에서 끝나는 스텝에는 근이 있습니다. 큰 집열기·작은 탱크·긴 스텝에서는 경사가 가팔라 Brent 법의 1e-9 K 정지 거리가 허용치보다 큰 에너지 잔차를 남기므로, enex 는 그 근을 float64 해상도까지 온도로 다시 좁힙니다. 펌프 열은 연속이 아닙니다. 이득이 0 이 되는 탱크 온도 `T*`(집열기 출구가 탱크와 같아지는 점)에서 펌프의 열과 전력이 집열기와 함께 멈추므로 열이 `비율 × E_stc_pump` 에서 0 으로 한꺼번에 줄어듭니다. 끝 온도가 이 점에 떨어지면 수지에 근이 없습니다. 스텝 내내 돌면 탱크가 `T*` 를 넘어(그 위에서는 멈춤), 스텝 내내 멈추면 `T*` 아래에서 끝납니다(그 아래에서는 돎). TMHP 의 `root_scalar`(Brent)는 `T*` 로 수렴해 그 점프의 잔차를 남긴 채 받아들입니다(2 L 탱크·1 W 펌프·2 시간에서 40.5 °C, −1,538 J). enex 는 그 잔차를 닫습니다. 다시 좁힌 구간이 이웃한 두 float64 온도까지 닫혔는데 양쪽 잔차가 허용치를 넘고 부호가 다르며, 위쪽에서 집열기 자신의 열과 펌프 전력이 정확히 0 이고 아래쪽에서 열이 양수이며, 집열기를 멈춘 채로 두면 점프가 사라질 때만(다른 장치의 점프, 연속인 경사에는 쓰지 않습니다) 그 구간을 `T*` 에 두고 운전 쪽의 몫 `d`(0 < d < 1)로 돌립니다. `d` 는 그 온도에서 루프를 끈 수지를 `dt × 운전 열` 로 나눈 값으로, 수지를 다른 구간과 같은 허용치 안에 닫습니다(Filippov 미끄럼 해). 열, 펌프 전력, `stc_duty`(`d × 비율`), 집열기 유량·열·엑서지 열이 모두 같은 몫을 따르므로 `Q_sub_stc` 는 다른 구간처럼 `Q_stc_pump_w_out − Q_stc_w_in` 과 같고, 다음 구간은 펌프가 멈춘 상태에서 시작합니다. 이 점을 벗어나면 같은 탱크 온도에서 enex 와 TMHP 의 열은 같습니다. 두 배치 모두, 저장 한계나 끓음 보호가 구간 시작부터 집열기를 세웠거나 구간 안에서 멈춰 운전 비율을 1 아래로 줄였으면 그 구간의 `stc_limit_hold`·`stc_boil_protected` 가 켜집니다. 펌프가 구간 전체를 돌았으면 다음 구간은 펌프가 도는 상태에서 시작합니다. 탱크 루프는 집열기의 `preheat_start_hour`–`preheat_end_hour` 를 쓰지 않습니다. 운전 창(`GasBoilerTank` 의 `stc_schedule`, 또는 `SolarCollectorTankLoop(stc, schedule=[...])` 의 `schedule`. `EB_STC_tank` 는 받지 않습니다)을 주면 그것이 추가 허가이고, 빈 목록이면 루프가 돌지 않습니다.

#### 3방 혼합 밸브

밸브는 온수 포트가 탱크, 냉수 포트가 상수인 온도조절식 혼합 밸브입니다. 상수가 목표 온도 이상이면 상수만으로 목표를 채우므로 탱크 물을 꺼내지 않습니다(온수 비율 0, 그래서 유출에 따른 보충도 없음. 지연 보충 모드에서 수위가 낮아 진행 중인 보충은 그대로 이어집니다). 탱크 온도와 상관없이 그렇습니다. 예를 들어 히터 정지, 탱크 20 °C, 상수·목표 40 °C 이면 40 °C 상수를 공급하고 모자란 열은 0 입니다. 상수가 목표보다 차가우면 온수 비율은 `(T_target − T_sup)/(T_tank − T_sup)` 를 [0, 1] 로 자른 값입니다. 탱크 물만으로도 목표에 못 미치면(탱크가 상수 이하인 경우 포함) 온수 포트를 끝까지 열어 탱크 물만 내보냅니다. 이때 급탕 온도는 목표보다 낮고, 모자란 열은 `Q_mix_w_out_unmet` 으로 보고합니다. 이 규칙에서 온수 비율은 탱크 온도에 대해 연속입니다. 상수가 목표보다 차가우면 탱크가 목표를 지나는 곳에서 비율이 1 이고, 상수가 목표 이상이면 0 으로 일정합니다. 그래서 스텝 안에서 탱크가 목표를 지나도 탱크 수지가 끝 온도에 대해 연속이고 근을 찾을 수 있습니다. 상수 예열기가 있어도 밸브 냉수 포트는 예열 전 상수이고, 예열된 물은 보충수 입구로만 들어갑니다.

섞는 쪽(우회 상수 `T_c` < 목표 `T_t` < 탱크 `T`)에서 유출 `α D` 를 같은 양의 보충수 `T_in` 이 채우면, 보충수가 우회 상수 위로 더하는 열을 `P = ρc·dV_in·(T_in − T_c)` 라 할 때 스텝 수지의 끝 온도 기울기는 `C + dt·UA − dt·d(Q_sub + P)/dT` 입니다. 보충수 온도가 일정하면 `−dt·dP/dT = ρc·dt·D (T_t − T_c)(T_in − T_c)/(T − T_c)²` 이고, `T_in ≥ T_c` 이면 음수가 아닙니다(`T_in = T_c` 이면 0 이고, 그때도 기울기는 `C + dt·UA > 0` 입니다). 장치가 바꾼 입구 `T_in(T)` 는 `−ρc·dt·dV_in·dT_in/dT` 를 더하므로 그 `P` 도 탱크 온도에 따라 늘면 안 됩니다(위 결합 계약). 수위 대역 보충은 빈 부피로 들어가는 일정한 유량을 더하는데, 이것도 음수가 아닌 기울기를 더합니다. 보충 유량이 고정이거나 보충이 없으면 유출 항이 서로 지워지고, 상한에 걸린 유출은 일정합니다. 순증가는 근이 많아야 하나임을 보일 뿐입니다. 수지가 연속이고 구간 양끝에서 부호가 바뀌면 근이 있습니다(충분조건이며, 연속은 요구하지 않습니다. 위 [탱크 모델과 풀이](#탱크-모델과-풀이)). 보충수가 우회 상수보다 차가우면 `−dt·dP/dT` 가 음수가 되어 수지가 근을 셋까지 가질 수 있습니다. 예를 들어 50 °C 에서 시작해 우회 35 °C, 보충 10 °C, 5,641.3 W 로 한 시간을 풀면 49.980 °C(120 L 유출)와 32.910 °C(360 L) 가 모두 근입니다. 같은 입력에 끝 상태가 여럿이므로 이 조합은 입력 오류로 거부합니다(위 [생성자](#생성자-키워드-전용)). 우회 상수가 목표 이상이면 밸브는 섞지 않습니다.

#### 이전 호출 형식에서 옮기기

- `determine_tank_refill_flow(dt, tank_level, dV_tank_w_out, V_tank_full, tank_always_full, prevent_simultaneous_flow, tank_level_lower_bound, tank_level_upper_bound, dV_tank_w_in_refill, is_refilling)` 는 `determine_tank_refill_flow(policy, level0, draw_requested, is_refilling) -> (MakeupPlan, is_refilling)` 로 바뀌었습니다. 보충 설정은 `RefillPolicy(tank_always_full, prevent_simultaneous_flow, dV_refill, level_lower, level_upper, level_min)` 로 한 번 만듭니다. 예전 반환값(보충 유량 또는 `None`)은 `plan.control_flow` 입니다. 그 스텝의 실제 보충 유량은 유출에 따라 달라지므로 `plan.inflow(dV_out, level0, V_full, dt)` 로 구합니다.
- `tank_mass_energy_residual(x, ctx, ctrl, dt, …)` (`[r_energy/C, r_mass]` 를 돌려주던 `fsolve` 용 함수)는 `tank_mass_energy_residual(T_end_K, inputs: TankStepInputs, Q_source) -> TankStepState` 로 바뀌었습니다. 한 스텝을 풀려면 `solve_tank_step(inputs, Q_source, T_cutoff_K)` 를 씁니다. 이 독립 함수들도 모델과 같은 규칙으로 수를 받습니다. `Q_source`(유한하고 0 이상), `T_cutoff_K`(`None` 또는 유한하고 0 K 초과), `tank_mass_energy_residual` 의 `T_end_K`·`Q_source`·`alp`, `TankStepInputs`·`TankProperties`·`RefillPolicy`·`MakeupPlan` 의 수 필드, `determine_tank_refill_flow` 의 `level0`, `update_refill_state` 의 `level_end`, `plan.inflow`·`plan.outflow_capacity` 의 인자, `determine_heat_source_on_off`·`check_hp_schedule_active` 의 온도·시각·창, `check_makeup_against_bypass` 의 온도, `TankProperties.heat_capacity` 의 수위, `valve_hot_fraction` 의 세 온도는 받은 그대로 검사한 뒤 Python float 로만 계산합니다. 그중 다음 값은 범위도 모델의 설정 검사와 같습니다. 절대온도(`TankStepInputs` 의 `T_start_K`·`T_sup_K`·`T_makeup_K`·`T_mix_target_K`·`T_amb_K`, `tank_mass_energy_residual` 의 `T_end_K`, `valve_hot_fraction` 의 온도)는 유한하고 0 K 초과, 온도조절기의 섭씨 온도·시각·창 시각과 `heat_capacity` 의 수위, 잔차의 `Q_source`·`alp` 는 유한해야 합니다. `TankStepInputs` 의 수위 `level_start` 가 유한하지 않으면 풀이가 부르는 `heat_capacity` 가 `level must be finite` 로 거부합니다. 그래서 `T_mix_target_K = NaN` 인 풀이가 같은 양을 인출하고 미충족 열 0 W 를 내거나, `(0, inf)` 창이 히터를 켜거나, NaN 시각이 히터를 끄지 않고 그 이름을 담은 `ValueError` 입니다. 급탕 요구 유량 `dV_mix_req` 는 유한하고 0 m³/s 이상이어야 합니다. 아니면 보충 방식과 관계없이 `TankStepInputs` 를 만들 때 `dV_mix_req must be finite and >= 0 m³/s` 입니다. 예전에는 이 값을 검사하지 않아, 입력과 보충 방식에 따라 이름 없는 수위 오류(`level must be finite`)로 끝나거나 오류 없이 잘못된 값을 돌려줬습니다. 보충 방식 `match_outflow` 에서 −1e-6 m³/s 는 음의 인출 유량(약 −8.2e-7 m³/s)을, 보충 없음(`MakeupPlan("none")`)에서 무한대는 끝 수위 0.05 와 무한대의 미충족 열을 냈습니다. 창은 창마다 형과 유한성을 함께 보므로 오류는 첫 번째로 틀린 창의 번호를 담습니다. 온도조절기는 켜짐·꺼짐 상태와 관계없이 시각과 창을 늘 검사합니다. `TankStepInputs` 의 `dt` 와 `plan.inflow`·`plan.outflow_capacity` 의 `dt` 는 유한한 양수여야 하며, 0 이면 이름 없는 `ZeroDivisionError` 대신 `dt must be finite and positive` 입니다. 그래서 `solve_tank_step(inputs, np.float32(3000))` 은 Python float 와 같은 28.509628470332 °C(독립 잔차 약 2.6e-8 J)를 내고, `np.float16` 출력이 Brent 법에 NaN 으로 들어가지 않으며, `True` 는 이름을 담은 `ValueError` 입니다. 데이터클래스는 수 필드를 float 로 저장합니다. 수위는 질량 수지에서 바로 나오므로 미지수가 아닙니다. 예전 함수는 서브시스템 전력을 열로 두 번 더하고 열용량을 `C_tank · level` 로 비례시켰습니다. 그래서 같은 이름의 호환 래퍼는 두지 않았습니다(그 결과를 재현하면 고친 오류가 되살아납니다).
- 결과 프레임을 다시 받는 공개 경로(`postprocess_exergy`, `steps_from_pieces`, `aggregate_pieces`, `is_dynamic_frame`, `tank_core_exergy`)는 없앴고 호환 래퍼도 두지 않았습니다. `analyze_dynamic` 의 결과와 `analyze_steady` 스냅숏에 엑서지 열이 이미 들어 있으므로 후처리를 따로 부를 필요가 없습니다. 다만 서브시스템이 하나라도 붙었거나(집열기·UV 램프·사용자 장치) PV 배선이 있는 모델(`EB_PV_ESS`)의 `analyze_steady` 스냅숏에는 엑서지 열이 없습니다. 그 장치의 상태가 동적 해석에서만 생기기 때문이며, 엑서지는 `analyze_dynamic` 으로 구합니다(위 [`analyze_steady`](#analyze_steadyt_tank_w-t0-q_heat_target-return_dicttrue)). 엑서지 보조 함수 `aggregate_subsystem_exergy`·`electricity_to_exergy` 도 실행 안에서만 쓰는 내부 함수(`_aggregate_subsystem_exergy`, `_electricity_to_exergy`)로 바꿨고 공개 별칭은 두지 않았습니다. 다른 사점에서 평가하려면 다른 `T0_schedule`(정상 스냅숏은 `T0`)로 다시 실행합니다. `T0` 는 탱크 열손실의 주위 온도이기도 하므로, 사점만 바꿔 같은 결과를 재평가하는 것은 같은 물리가 아닙니다. 고친 구간 행에서 스텝 행을 다시 만드는 경로도 없습니다. `model.pieces` 는 진단용으로만 읽습니다.
- 밸브가 섞을 수 있을 때(우회 상수 < 급탕 목표) 우회 상수보다 차가운 보충수는 이제 `ValueError` 입니다. 생성할 때, `analyze_dynamic`·`analyze_steady` 를 부를 때마다, `solve_tank_step` 에 넘기는 `TankStepInputs` 를 만들 때, 장치의 `T_tank_w_in_override_K` 를 평가할 때 봅니다. 예전에는 이런 입력에서 근을 셋까지 갖는 수지 가운데 하나를 골랐습니다. 보충수를 우회 상수 이상으로 두거나(같은 상수면 같게) `T_sup_w_schedule` 을 쓰면 됩니다. 저장소의 예제·README 는 모두 보충수와 우회 상수가 같아 결과가 그대로입니다.
- 정격·효율·용량·온도·온도조절기 경계와 탱크 값에 문자열·`bool`·`None`·복소수·NumPy 시간 간격(`np.timedelta64`)·날짜를 주면 이제 생성·호출 때 이름을 담은 `ValueError` 입니다(예전에는 생성과 정상 검사를 지나 동적 실행에서 이름 없는 `TypeError`, 또는 `True` 가 1 로 쓰였습니다). 값은 받은 그대로 검사한 뒤 Python `float` 로 바꿔 그 속성에 다시 넣고, 계산은 그 float 만 씁니다. 그래서 `np.float16`·`np.float32` 정격과 경계도 같은 값의 Python float 와 결과가 비트 단위로 같고, 실행 뒤 그 속성의 형은 `float` 입니다. 집열기 값(`dV_stc_w`, `E_stc_pump`, TMHP 집열기 계수, 보호 온도, `preheat_start_hour`·`preheat_end_hour`)도 받은 그대로 검사하지만, Python `float`·`int` 가 아닌 값(NumPy 수 등)의 float 는 모델이 놓아 계산에 쓰는 집열기 복사본에만 넣습니다. 사용자의 집열기 객체는 생성과 실행 뒤에도 준 값과 형 그대로입니다(`np.float32` 시각은 `np.float32` 로 남고, 계산은 그 float 로 합니다). PV·ESS 값도 받은 그대로 검사하지만, 그 float 는 모델이 실행마다 만드는 PV 배열·배터리 사본에만 넣으므로 사용자의 `pv`·`ess` 객체는 준 값과 형 그대로입니다. UV 램프(`lamp_watts`, `exposure_sec`, `period_sec`) 값은 받은 그대로 검사하고, Python `float`·`int` 가 아닌 값만 램프 객체에 그 값의 float 로 다시 넣습니다. 이미 Python 수인 값은 건드리지 않으므로, 클래스 기본값을 가리는 인스턴스 속성을 새로 만들지 않습니다. 장치 하나의 값 가운데 하나라도 그 장치 검사에서 거부되면 그 장치의 값은 하나도 바꾸지 않습니다. 다만 설정 검사 전체가 나중 단계에서 실패해도 앞 단계에서 이미 받아들인 수는 되돌리지 않습니다. 그래서 거부된 설정이 모델·장치의 수를 `float(값)` 으로 바꿔 둔 채 남길 수 있습니다. NumPy·Python 실수와 크기 2**53 이하의 정수는 값이 그대로이고 형만 바뀝니다. 그보다 큰 정수나 `Fraction` 같은 다른 정확한 수는 가장 가까운 float 로 반올림되는데, 받아들인 설정도 늘 그 float 로 계산합니다. UV 램프 어댑터의 점등 일정은 검사할 때마다 램프의 현재 값으로 다시 만들므로, 거부된 설정 뒤에는 그 현재 값을 따를 수 있습니다(실행은 늘 다시 검사한 뒤 일정을 읽으므로 결과에는 영향이 없습니다). 다시 넣는 대상은 위에 적은 속성뿐입니다. 운전 창 시각(`on_schedule`, `stc_schedule`)은 검사만 하고 다시 넣지 않으며, 쓸 때마다 그 float 로 읽습니다. 집열기 `preheat_start_hour`·`preheat_end_hour` 는 위 집열기 값처럼 복사본에서만 float 가 됩니다. `analyze_steady` 의 인자(`T_tank_w`, `T0`, `Q_heat_target`)는 검사한 float 로 계산하고, `Q_heat_target` 은 켜짐·꺼짐(직화식은 목표 열)을 정하는 데만 쓰여 탱크 스냅숏에는 나오지 않습니다. 켈빈 속성 설정자(`T_sup_w_K`, 가스의 `T_mix_w_out_K`·`T_tank_w_in_K`)는 받은 값을 바꾸기 전에 검사하고, 실수가 아니면 그 자리에서 `ValueError` 입니다. 일정(`T0_schedule`, `T_sup_w_schedule`, `I_DN_schedule`, `I_dH_schedule`, 급탕 비율, 운전 창 시각)은 형 변환 전에 원소마다 검사하고, 일정 이름과 첫 번째로 어긴 위치를 담은 `ValueError` 입니다(예전에는 `[True]` 가 1 °C, `'20'` 이 20 °C, `complex(20, NaN)` 이 허수부를 버린 20 °C 로 쓰였습니다). 리스트·튜플은 배열을 만들기 전에 원소를 보므로, 안에 든 리스트·배열·0차원 배열(`[np.array([np.timedelta64(20, 'ns')])]` 등)은 그 위치를 담아 거부합니다. 마스크된 원소가 있는 NumPy 마스크 배열은 `T0_schedule[2] is masked` 처럼 거부하고(가려진 값이 쓰이지 않게), 마스크된 원소가 없으면 그 데이터로 씁니다. 마스크는 원소의 형보다 먼저 보므로, 마스크된 원소가 있으면 그 앞 원소의 형 오류보다 마스크 오류가 먼저 보고됩니다(`np.ma.array(['oops', 4], dtype=object, mask=[False, True])` 은 `T0_schedule[1] is masked`). 날짜(`datetime64`)·시간 간격(`timedelta64`) 형 배열과 Series 는 통째로 거부합니다. 열 하나짜리 `DataFrame` 은 배열처럼 그 값으로 읽고(예전에는 열 이름이 일정이 되었습니다), dict 같은 매핑은 거부합니다. float 범위를 넘는 정수(`10**400`)는 그 위치를 담은 `... must be a real number within the float range` 입니다. 운전 창 오류는 창 번호를 담습니다(`on_schedule[1] start hour must be a real number`, `on_schedule[1] hours must be finite`). 직화식 `GasBoiler` 도 같은 규칙입니다. 장치가 선언한 파괴 `Xc` 가 실수가 아닌 Series(불리언·복소수·날짜·object 등)이거나 실수가 아닌 값(`np.timedelta64` 포함)이어도 `ValueError` 입니다.
- `calc_exergy` 를 가진 사용자 서브시스템은 이제 자기 엑서지 파괴를 `SubsystemExergy(..., Xc=...)` 로 선언해야 합니다(위 [결합 계약](#서브시스템-결합-계약)). 예전처럼 `Xc` 없이 만들면 `TypeError` 입니다. 장치가 따로 파괴를 내지 않으면 `Xc=0.0` 을 줍니다. `EB_PV_ESS` 의 `Xc_sys_tot` 은 집열기 `Xc_stc` 만 따로 더하던 규칙 대신 이 선언의 합(`Xc_sub`)을 더하므로, 집열기만 붙은 실행의 값은 같고 다른 파괴 장치를 붙인 실행은 그 파괴가 새로 들어갑니다.
- `EB_PV_ESS` 는 이제 주어진 `pv`·`ess` 를 바꾸지 않습니다. 예전에는 실행이 주어진 배터리를 직접 충방전해 성공한 실행 뒤 `ess.SOC_ess` 가 마지막 스텝의 충전 상태였고, NumPy 정격은 그 float 로 바뀌어 남았습니다. 이제 실행마다 두 장치의 사본으로 검사·배치·충전하므로 `ess.SOC_ess` 와 두 장치의 값은 준 그대로이고, 실행 끝의 충전 상태는 결과 열에서 `df["SOC_ess [-]"].iat[-1]` 로 읽습니다. 다음 실행도 늘 `SOC_init` 에서 시작하므로, 이어서 돌리려면 그 값을 `ess.SOC_init` 에 넣습니다. 장치가 클래스의 메서드를 덮는 호출 가능한 값(되돌려 넣은 바운드 메서드 등)을 스스로 들고 있으면 이제 `TypeError` 이므로 `del` 로 지웁니다. 그 값이 하위 클래스의 슬롯에 있으면 슬롯이 없는 클래스로 장치를 새로 만듭니다.
- 집열기가 클래스의 메서드를 덮는 호출 가능한 값(되돌려 넣은 바운드 `plane_irradiance` 등)을 스스로 들고 있으면 이제 `TypeError` 입니다. 예전에는 모델의 집열기 사본이 그 속성으로 주어진 집열기의 메서드를 불러, 배치한 시계와 검사한 정격 대신 주어진 집열기의 시계와 정격으로 계산했습니다. `del` 로 지웁니다.
- 모델이 설정을 검사하거나 동적 실행을 하는 동안 그 검사·실행이 부르는 코드(장치의 `step`·메서드, 수의 변환, 경고 필터 등)에서 모델을 만들거나 검사·실행하거나 집열기 어댑터를 검사·배치하면 이제 `RuntimeError` 입니다. 그동안 모델의 설정을 넣거나 지워도 그렇습니다(위 [동적 저장 탱크 모델](#동적-저장-탱크-모델)). 다른 스레드가 검사·실행·스냅숏 중인 모델을 검사·실행하거나 그 설정을 넣거나 지우는 것, 다른 스레드가 설정을 넣는 중인 모델을 검사·실행하는 것도 `RuntimeError` 입니다. 예전에는 막지 않았습니다. 그런 호출은 검사·실행 앞이나 뒤로 옮깁니다.
- 하위 클래스가 고친 `validate_configuration` 이 기본 검사를 부르지 않아도, 동적 실행과 `analyze_steady` 는 이제 그 뒤에 기본 검사를 합니다. 예전에는 기본 검사 없이 계산했습니다. 고친 메서드가 기본 검사의 오류를 잡아 넘기면 이제 실행과 스냅숏이 그 오류를 냅니다. 예전에는 검사를 통과하지 못한 설정(음수 히터 등)이나 앞 실행이 검사한 장치로 계산했습니다.
- 실행과 `analyze_steady` 안에서 부른 하위 클래스의 `validate_configuration` 이 모델의 공개 속성을 바꾸면 이제 `RuntimeError` 입니다. 예전에는 하위 클래스의 규칙을 통과한 뒤에 바뀐 값으로도 계산했습니다. 그런 값 정리는 실행 전에 합니다.

#### 결과 열 (공통)

`time [s]`, `dt [s]`, `n_pieces [-]` (부분 구간 수), `T0 [°C]`, `T_tank_w_start [°C]`, `tank_level_start [-]`, `T_tank_w [°C]` (스텝 끝), `tank_level [-]`, `T_sup_w [°C]`, `T_tank_w_in [°C]` (실제 보충수 입구), `T_tank_w_out [°C]` (밸브 온수 포트로 나간 탱크 물, 유출 유량 가중; 구간이 하나면 `T_tank_w` 와 같음), `T_mix_w_out [°C]` (급탕이 없으면 NaN), `dV_mix_w_out_req`, `dV_mix_w_out`, `dV_mix_w_out_unmet`, `dV_tank_w_out`, `dV_tank_w_in`, `dV_mix_sup_w_in` [m³/s] (0 유량은 0 으로 보고), `Q_mix_w_out_unmet`, `Q_tank_loss`, `Q_sub_tank`, `E_sub`, `E_tot` [W].

#### 엑서지

- 비엑서지 `b(T) = T − T0 − T0 ln(T/T0)` (열용량당). 저장 엑서지 `Xst_tank = (C(L1) b(T1) − C(L0) b(T0_start)) / dt` 로 첫 스텝과 수위 변화를 포함합니다. 두 재고 모두 그 스텝의 사점 온도로 평가하므로, 사점 온도가 스텝 사이에 바뀔 때 생기는 재고 재평가분은 저장으로 보고하지 않습니다(각 스텝 수지는 그 스텝의 사점에서 닫힘).
- `Xc_mix = X_tank_w_out + X_mix_sup_w_in − X_mix_w_out`, `Xc_tank` 는 위 모델별 정의. 모든 구성요소 파괴의 합은 경계 수지(입력 엑서지 − 생산물 − 손실 − 저장)와 같습니다.
- 엑서지는 부분 구간마다 구간 상태로 계산한 뒤 시간 평균합니다(엑서지는 온도에 대해 선형이 아니라 평균 온도로는 구할 수 없음). 사점은 스텝 안에서 일정하므로 나뉜 스텝의 `Xst_tank` 는 구간 재고 차의 합, 곧 스텝 처음과 끝 재고의 차입니다. 엑서지는 실행 안에서 한 번만 계산합니다. 나뉜 행(`n_pieces > 1`)의 엑서지 열은 구간에서 적분한 값이고, 선형 합계(`X_tot_sys`, `Xc_sys_tot`)는 그 행의 항으로 다시 더하며, 비율 열(`X_eff_sys`, `cop_grid`, `ex_eff_sys`)은 구간 비율을 평균하지 않고 그 행의 적분한 율에서 다시 계산합니다. 결과 프레임을 다시 받아 엑서지를 계산하는 공개 함수는 없습니다(아래 「이전 호출 형식에서 옮기기」).
- 전기 → 엑서지 복사는 허용 목록(`E_heater`, `E_uv`, `E_stc_pump`)만 적용하며 연료 열(`E_NG`)은 바꾸지 않습니다. 복사로 생긴 열(`X_heater`, `X_uv`, `X_stc_pump`)은 원래 전력 열의 주인(호스트 또는 그 전력을 낸 서브시스템) 것입니다. 다른 서브시스템이 같은 이름의 결과 열·엑서지 열을 내거나 그 열의 집계 규칙을 주면 `ValueError` 입니다. 복사로 생긴 열은 나뉜 스텝에서도 집계한 전력 열 값을 옮겨 받으므로, 전력을 낸 서브시스템도 그 열에는 규칙을 줄 수 없습니다(`subsystem 'lamp' sets the aggregation of 'X_uv [W]', which the host copies from 'E_uv [W]' in every row; ...` 같은 `ValueError`). 규칙은 전력 열에 줍니다. 다른 열의 유량 가중치로 복사 열을 지정하면 같은 값을 담은 전력 열로 가중하고, 전력 열은 한 번만 읽습니다. 복사 열의 이름과 같은 키(같고 해시도 같은 `np.str_`·`collections.UserString` 등)로 지정해도 같습니다. 집열기는 자기 `X_stc_pump` 를 엑서지 열로 낼 수 있고, 그러면 그 열은 복사가 아니라 집열기의 엑서지 열이라 집열기가 규칙을 줄 수 있습니다.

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
- `t` (float 또는 배열): 양의 시간 [s]. 배열이면 순서와 모양에 상관없이 받습니다.
- `ks` (float): 지반 열전도율 [W/mK]
- `as_` (float): 지반 열확산율 [m²/s]
- `rb` (float): 보어홀 반경 [m]
- `H` (float): 보어홀 높이 [m]

**출력:**
- 스칼라·0차원 `t`: `float` g-function 값 [mK/W]
- 배열 `t`: 같은 개수의 평평한(1차원) 배열(길이 1인 배열도 배열로 돌려줌, 빈 배열은 빈 배열)

**참고:** 스칼라 결과는 입력값 그대로(반올림 없이, 자료형까지 구분해) 최근 1,024건을 캐시합니다. 열확산율 등을 반올림한 값으로 캐시를 공유하지 않으므로 아주 가까운 두 입력도 따로 계산됩니다. 배열 입력은 캐시하지 않고 한 번에 계산합니다.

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

7. **저장 탱크 모델**: `ElectricBoiler`·`GasBoilerTank`·`SolarAssistedGasBoiler`·`EB_*` 는 `system_update()` 가 없습니다. `analyze_steady`·`analyze_dynamic` 의 반환값을 씁니다(위 [동적 저장 탱크 모델](#동적-저장-탱크-모델)).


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

`enex_analysis.tank_stratification_model.StratifiedTankTDMA` — 노드 `N` 개(맨 위가 노드 1, 배열 첨자 0)의 1차원 성층 온수 탱크를 후진 오일러로 한 스텝씩 진행하는 독립 모델입니다. 부력에 의한 혼합은 유효 열전도율로 넣습니다. 이 패키지의 다른 모델은 이 클래스를 쓰지 않고, 패키지 루트(`enex_analysis`)에서 내보내지도 않습니다. `from enex_analysis.tank_stratification_model import StratifiedTankTDMA` 로 가져옵니다. 패키지 루트에서 가져오면 `ImportError` 입니다.

#### 입력 파라미터
- `H`, `N`, `r0`: 탱크 높이 [m], 노드 개수(1 이상의 정수), 내부 반경 [m]
- `x_shell`, `x_ins`, `k_shell`, `k_ins`: 벽과 단열재의 두께 [m]·열전도율 [W/(m·K)]
- `h_w`, `h_o`, `C_d_mix`: 내부·외부 열전달 계수 [W/(m²·K)], 혼합 계수 [-]
- 노드마다 주위로 가는 열 컨덕턴스는 `calc_node_UA_arr` 로 구합니다(옆면 조각, 맨 위·맨 아래 노드는 끝판을 더함).

#### 주요 메서드
- `update_tank_temp(T, dt, T_in, dV_use, T_amb, T0, heater_node=None, heater_capacity=None, loop_outlet_node=None, loop_inlet_node=None, dV_loop=0.0, Q_loop=0.0)`: 노드 온도 배열 `T` [K] 를 `dt` [s] 만큼 진행한 새 배열을 돌려줍니다. 노드 번호는 1부터 셉니다. 급탕은 맨 위 노드에서 나가고 상수는 맨 아래 노드로 들어옵니다. 외부 루프는 `loop_outlet_node` 에서 나가 `Q_loop` [W] 만큼 데워져 `loop_inlet_node` 로 돌아옵니다. `T0` 는 엑서지용 사점 온도로 저장만 하고 수지에는 쓰지 않습니다.
- `effective_conductivity(T_upper, T_lower)`: 이웃한 두 노드의 유효 열전도율
- `info(as_dict=False, precision=3)`: 탱크 설정 요약

노드 방정식은 `enex_analysis.tdma.solve_tridiagonal_with_entry` 로 풉니다(Thomas 법, 루프 계수가 띠 밖에 놓이면 Sherman–Morrison). 이 풀이기와 `enex_analysis.tdma.TDMA` 는 엄밀한 행 대각지배 행렬만 받고, 그 밖의 행렬은 `ValueError` 로 거절합니다. 탱크 행렬은 정확히 조립하면 늘 대각지배지만, 극단 입력에서 반올림한 계수가 그 여유를 잃으면 그 스텝은 풀지 않고 `ValueError` 를 냅니다.
---
