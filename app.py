import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sympy import symbols, sympify, lambdify, diff, integrate, Interval
from sympy.core.sympify import SympifyError

st.set_page_config(page_title="미분·적분 시각화", page_icon="🧮", layout="wide")

# ---------------------------
# 기본 UI
# ---------------------------
st.title("🧮 미분·적분 시각화 (Streamlit)")
st.write("""
- **미분**: 정의 \\(\\displaystyle f'(a)=\\lim_{h\\to 0}\\frac{f(a+h)-f(a)}{h}\\) 를 슬라이더로 확인  
- **적분**: 리만 합(Left/Right/Mid)으로 면적(근사)을 시각화  
- 아래 기본 예시: `6*x**2 + 7*x + 8`
""")

# ---------------------------
# 좌측 사이드바: 입력
# ---------------------------
with st.sidebar:
    st.header("⚙️ 설정")
    func_str = st.text_input(
        "함수 f(x)",
        value="6*x**2 + 7*x + 8",
        help="Sympy 표현식 사용: sin(x), cos(x), exp(x), log(x), abs(x), pi 등"
    )
    xmin, xmax = st.slider("x 범위", -10.0, 10.0, (-2.0, 6.0), step=0.1)
    x_samples = st.slider("곡선 샘플 개수 (플롯 해상도)", 200, 2000, 800, step=100)

    st.markdown("---")
    st.subheader("미분 설정")
    a_point = st.slider("미분 기준점 a", xmin, xmax, 1.0, step=0.1)
    h = st.slider("h (차분 간격)", 0.0001, 2.0, 0.5, step=0.0001, format="%.4f")
    show_tangent = st.checkbox("접선도 함께 보기", True)

    st.markdown("---")
    st.subheader("적분 설정")
    A, B = st.slider("적분 구간 [A, B]", xmin, xmax, (0.0, 3.0), step=0.1)
    n = st.slider("구간 분할 수 n", 2, 400, 20, step=1)
    method = st.radio("리만 합 방식", ["Left", "Mid", "Right"], index=1, horizontal=True)

# ---------------------------
# 함수 파싱 및 람다화
# ---------------------------
x = symbols('x', real=True)
try:
    f_sym = sympify(func_str)
except SympifyError:
    st.error("함수 파싱 오류입니다. 수식을 다시 확인해주세요.")
    st.stop()

# 안전한 수치 함수
f = lambdify(x, f_sym, modules=["numpy"])

# 심볼릭 미분/적분 (표시용; 실패해도 앱은 동작)
try:
    fprime_sym = diff(f_sym, x)
    fint_sym = integrate(f_sym, (x, A, B))
except Exception:
    fprime_sym, fint_sym = None, None

# ---------------------------
# 본문 탭
# ---------------------------
tab1, tab2 = st.tabs(["📈 미분 시각화", "🧊 적분(리만 합) 시각화"])

# ===========================
# 탭 1: 미분 (차분 몫)
# ===========================
with tab1:
    st.subheader("미분: 차분 몫으로 근사")
    colL, colR = st.columns([2,1], gap="large")

    xs = np.linspace(xmin, xmax, x_samples)
    try:
        ys = f(xs)
    except Exception as e:
        st.error(f"함수 값 평가 중 오류: {e}")
        st.stop()

    # 차분 몫
    try:
        fa = float(f(a_point))
        fah = float(f(a_point + h))
        diff_quot = (fah - fa) / h
    except Exception as e:
        st.error(f"차분 몫 계산 오류: {e}")
        st.stop()

    # 접선 직선: y = f(a) + f'(a)*(x - a) (여기서는 f'(a) ≈ diff_quot)
    tangent = fa + diff_quot * (xs - a_point)

    # 플롯
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, ys, label="f(x)")
    ax.scatter([a_point, a_point + h], [fa, fah], zorder=5)
    ax.plot([a_point, a_point + h], [fa, fah], linestyle="--", label="secant")
    if show_tangent:
        ax.plot(xs, tangent, linestyle=":", label="tangent @ a")
    ax.axvline(a_point, linestyle=":", linewidth=1)
    ax.set_xlim([xmin, xmax])
    ax.set_title("미분 시각화 (차분 몫 & 접선)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig, use_container_width=True)

    # 수치/심볼릭 값 요약
    with colR:
        st.markdown("### 결과 요약")
        st.latex(r"f'(a)\approx \frac{f(a+h)-f(a)}{h}")
        st.write(f"- 선택: **a = {a_point:.4f}**, **h = {h:.4f}**")
        st.write(f"- **f(a)** = {fa:.6f}")
        st.write(f"- **f(a+h)** = {fah:.6f}")
        st.write(f"- **차분 몫 근사 f'(a) ≈** `{diff_quot:.6f}`")
        if fprime_sym is not None:
            try:
                fprime_exact = float(lambdify(x, fprime_sym, "numpy")(a_point))
                st.write(f"- (심볼릭) **f'(a)** = `{fprime_exact:.6f}`")
                st.caption(f"f'(x) = {str(fprime_sym)}")
            except Exception:
                st.caption("심볼릭 미분값 평가 실패(구간/함수 확인 필요).")

# ===========================
# 탭 2: 적분 (리만 합)
# ===========================
with tab2:
    st.subheader("정적분: 리만 합 근사")
    # 리만 합 노드
    A_, B_ = (A, B) if A <= B else (B, A)
    X = np.linspace(A_, B_, n+1)
    dx = (B_ - A_) / n

    if method == "Left":
        nodes = X[:-1]
    elif method == "Right":
        nodes = X[1:]
    else:  # Mid
        nodes = (X[:-1] + X[1:]) / 2

    try:
        heights = f(nodes)
    except Exception as e:
        st.error(f"리만 합 함수 평가 오류: {e}")
        st.stop()

    approx_area = float(np.sum(heights * dx))

    xs = np.linspace(xmin, xmax, x_samples)
    ys = f(xs)

    fig2, ax2 = plt.subplots(figsize=(9, 4.5))
    ax2.plot(xs, ys, label="f(x)")
    ax2.fill_between(xs, ys, where=(xs>=A_)&(xs<=B_), alpha=0.1)

    # 직사각형 그리기
    for i in range(n):
        left = A_ + i*dx
        right = left + dx
        if method == "Left":
            x_i = left
        elif method == "Right":
            x_i = right
        else:  # Mid
            x_i = (left + right)/2.0
        try:
            h_i = float(f(x_i))
        except Exception:
            h_i = 0.0
        ax2.add_patch(
            plt.Rectangle((left, 0), dx, h_i, alpha=0.3, linewidth=0.5)
        )

    ax2.set_xlim([xmin, xmax])
    ax2.set_title(f"리만 합 ({method}) · n={n}, dx={dx:.4f}, 근사면적 ≈ {approx_area:.6f}")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2, use_container_width=True)

    # 심볼릭 적분값(가능하면)
    if fint_sym is not None:
        try:
            st.write(f"**(심볼릭) ∫ f(x) dx from {A_} to {B_} =** `{float(fint_sym):.6f}`")
            st.caption(f"∫ f(x) dx = {str(integrate(f_sym, x))},  구간 [{A_}, {B_}]")
        except Exception:
            st.caption("심볼릭 정적분값 평가 실패(구간/함수 확인 필요).")

# ---------------------------
# 도움말
# ---------------------------
with st.expander("📘 사용 팁 / 함수 예시"):
    st.markdown("""
- **함수 입력 예시**  
  - `6*x**2 + 7*x + 8`  
  - `sin(x) + 0.5*x`  
  - `exp(-x**2)`  
  - `abs(x)`, `log(x)` (정의역 주의)

- **미분**: `h → 0` 로 줄이면 접선 기울기(미분계수)에 수렴  
- **적분**: `n`(분할 수)를 키우면 리만 합이 정적분에 수렴  
- **구간/정의역 확인**: `log(x)`, `sqrt(x)` 등은 `x>0`에서만 정의
""")   # ← 꼭 닫기

