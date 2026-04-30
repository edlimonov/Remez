import mpmath as mp

# ============================================================
# Настройки точности
# ============================================================
mp.mp.dps = 100


# ============================================================
# Целевая функция S(t)
#
# H0(x) = x * (2/pi + x^2 * S(x^2))
# ============================================================
def S_of_t(t):
    t = mp.mpf(t)
    if t == 0:
        return -2 / (9 * mp.pi)
    x = mp.sqrt(t)
    return (mp.struveh(0, x) / x - 2 / mp.pi) / t


# ============================================================
# Рациональная функция R(t) = P(t)/Q(t)
#
# P(t) = a0 + a1 t + ... + am t^m
# Q(t) = 1 + b1 t + ... + bn t^n
# ============================================================
def eval_rational(t, a_coeffs, b_coeffs):
    t = mp.mpf(t)

    # Horner для P
    p = mp.mpf('0')
    for c in reversed(a_coeffs):
        p = p * t + c

    # Horner для Q
    q = mp.mpf('1')
    if b_coeffs:
        q = b_coeffs[-1]
        for c in reversed(b_coeffs[:-1]):
            q = q * t + c
        q = q * t + 1

    return p / q


# ============================================================
# Аппроксимация H0 через найденный рациональный R
# ============================================================
def eval_H0_approx(x, a_coeffs, b_coeffs):
    x = mp.mpf(x)
    t = x * x
    r = eval_rational(t, a_coeffs, b_coeffs)
    return x * (2 / mp.pi + t * r)


# ============================================================
# Нормировка t -> z = t / b,  z in [0,1]
#
# Мы аппроксимируем F(z) = S(b z)
# Это обычно устойчивее, чем работать напрямую по t на [0,b].
# ============================================================
class StruveH0Remez:
    def __init__(self, m, n, b_interval):
        self.m = int(m)
        self.n = int(n)
        self.b = mp.mpf(b_interval)

        if self.m < 0 or self.n < 0:
            raise ValueError("m and n must be >= 0")
        if self.b <= 0:
            raise ValueError("b_interval must be > 0")

    def F(self, z):
        z = mp.mpf(z)
        return S_of_t(self.b * z)

    def eval_r_on_z(self, z, a_coeffs, b_coeffs):
        return eval_rational(z, a_coeffs, b_coeffs)

    def eval_h0(self, x, a_coeffs, b_coeffs):
        x = mp.mpf(x)
        t = x * x
        z = t / self.b
        r = self.eval_r_on_z(z, a_coeffs, b_coeffs)
        return x * (2 / mp.pi + t * r)

    # --------------------------------------------------------
    # Решение линейной системы Ремеза на фиксированных узлах z_k
    #
    # Ищем:
    #   R(z)=P(z)/Q(z),   Q(0)=1
    #
    # Линеаризованный шаг:
    #   P(z_k) - F(z_k) Q(z_k) + (-1)^(k+1) E = F(z_k)
    #
    # неизвестные: a0..am, b1..bn, E
    # --------------------------------------------------------
    def solve_remez_system(self, z_nodes):
        N = self.m + self.n + 2
        if len(z_nodes) != N:
            raise ValueError(f"Need exactly {N} alternation nodes")

        A = mp.matrix(N, N)
        rhs = mp.matrix(N, 1)

        for k, z in enumerate(z_nodes):
            fz = self.F(z)
            col = 0

            # Коэффициенты при a_i
            zp = mp.mpf('1')
            for _ in range(self.m + 1):
                A[k, col] = zp
                zp *= z
                col += 1

            # Коэффициенты при b_j
            zp = z
            for _ in range(1, self.n + 1):
                A[k, col] = -fz * zp
                zp *= z
                col += 1

            # Коэффициент при E
            A[k, col] = (-1) ** (k + 1)

            rhs[k] = fz

        sol = mp.lu_solve(A, rhs)

        a_coeffs = [sol[i] for i in range(self.m + 1)]
        b_coeffs = [sol[self.m + 1 + j] for j in range(self.n)]
        E = sol[-1]

        return a_coeffs, b_coeffs, E

    # --------------------------------------------------------
    # Ошибка e(z)=F(z)-R(z)
    # --------------------------------------------------------
    def error_on_z(self, z, a_coeffs, b_coeffs):
        return self.F(z) - self.eval_r_on_z(z, a_coeffs, b_coeffs)

    # --------------------------------------------------------
    # Плотная сетка + поиск локальных экстремумов ошибки
    # --------------------------------------------------------
    def find_error_extrema(self, a_coeffs, b_coeffs, grid_size=4000):
        if grid_size < 50:
            raise ValueError("grid_size too small")

        zs = [mp.mpf(i) / (grid_size - 1) for i in range(grid_size)]
        es = [self.error_on_z(z, a_coeffs, b_coeffs) for z in zs]

        extrema = []

        # левый край
        extrema.append((zs[0], es[0]))

        # внутренние точки
        for i in range(1, grid_size - 1):
            e0, e1, e2 = es[i - 1], es[i], es[i + 1]
            if (e1 >= e0 and e1 >= e2) or (e1 <= e0 and e1 <= e2):
                extrema.append((zs[i], e1))

        # правый край
        extrema.append((zs[-1], es[-1]))

        return extrema

    # --------------------------------------------------------
    # Выбрать N=m+n+2 точек с чередованием знаков
    #
    # Здесь стратегия простая:
    # 1) берём экстремумы
    # 2) идём слева направо
    # 3) склеиваем подряд идущие одинакового знака, оставляя
    #    самый большой по модулю
    # 4) если экстремумов слишком много, выкидываем наименее сильные
    # --------------------------------------------------------
    def select_alternation_points(self, extrema):
        N = self.m + self.n + 2
        extrema = sorted(extrema, key=lambda p: p[0])

        # убрать нулевые и слишком маленькие ошибки
        filtered = []
        tiny = mp.mpf('1e-50')
        for z, e in extrema:
            if abs(e) > tiny:
                filtered.append((z, e))

        if not filtered:
            raise RuntimeError("No nontrivial extrema found")

        # группировка по знаку: в каждой группе оставляем максимум по модулю
        groups = []
        current_group = [filtered[0]]

        for z, e in filtered[1:]:
            if mp.sign(e) == mp.sign(current_group[-1][1]):
                current_group.append((z, e))
            else:
                best = max(current_group, key=lambda p: abs(p[1]))
                groups.append(best)
                current_group = [(z, e)]

        best = max(current_group, key=lambda p: abs(p[1]))
        groups.append(best)

        # Если групп мало, fallback: взять крупнейшие по модулю и отсортировать
        if len(groups) < N:
            biggest = sorted(filtered, key=lambda p: abs(p[1]), reverse=True)[:N]
            biggest = sorted(biggest, key=lambda p: p[0])
            return [z for z, _ in biggest]

        # Если групп много, оставляем N самых сильных
        if len(groups) > N:
            groups = sorted(groups, key=lambda p: abs(p[1]), reverse=True)[:N]
            groups = sorted(groups, key=lambda p: p[0])

            # Проверим чередование, а если нарушилось — доберём аккуратно
            repaired = [groups[0]]
            for item in groups[1:]:
                if mp.sign(item[1]) != mp.sign(repaired[-1][1]):
                    repaired.append(item)

            if len(repaired) < N:
                remaining = [g for g in groups if g not in repaired]
                for item in remaining:
                    if len(repaired) >= N:
                        break
                    if mp.sign(item[1]) != mp.sign(repaired[-1][1]):
                        repaired.append(item)

            groups = repaired

        # Если после ремонта всё равно мало, добираем из исходных
        if len(groups) < N:
            used = set((z, e) for z, e in groups)
            for item in sorted(filtered, key=lambda p: abs(p[1]), reverse=True):
                if item in used:
                    continue
                if len(groups) == 0:
                    groups.append(item)
                elif mp.sign(item[1]) != mp.sign(groups[-1][1]):
                    groups.append(item)
                if len(groups) >= N:
                    break

        groups = sorted(groups, key=lambda p: p[0])

        if len(groups) != N:
            raise RuntimeError(
                f"Failed to build {N} alternation points; got {len(groups)}"
            )

        return [z for z, _ in groups]

    # --------------------------------------------------------
    # Начальные узлы: чебышёвские на [0,1]
    # --------------------------------------------------------
    def initial_nodes(self):
        N = self.m + self.n + 2
        nodes = []
        for k in range(N):
            u = mp.cos(mp.pi * k / (N - 1))   # [-1,1]
            z = (u + 1) / 2                   # [0,1]
            nodes.append(z)
        return sorted(nodes)

    # --------------------------------------------------------
    # Основной цикл Ремеза
    # --------------------------------------------------------
    def fit(self, max_iter=15, grid_size=6000, verbose=True):
        z_nodes = self.initial_nodes()

        last_a = None
        last_b = None
        last_E = None

        for it in range(max_iter):
            a_coeffs, b_coeffs, E = self.solve_remez_system(z_nodes)
            extrema = self.find_error_extrema(a_coeffs, b_coeffs, grid_size=grid_size)
            new_nodes = self.select_alternation_points(extrema)

            # диагностика по новым узлам
            errs = [self.error_on_z(z, a_coeffs, b_coeffs) for z in new_nodes]
            abs_errs = [abs(e) for e in errs]
            spread = max(abs_errs) - min(abs_errs)
            maxerr = max(abs_errs)

            if verbose:
                print(
                    f"iter={it:2d}  "
                    f"|E|~{mp.nstr(abs(E), 12)}  "
                    f"maxerr~{mp.nstr(maxerr, 12)}  "
                    f"spread~{mp.nstr(spread, 12)}"
                )

            z_nodes = new_nodes
            last_a = a_coeffs
            last_b = b_coeffs
            last_E = E

        return {
            "a_coeffs": last_a,
            "b_coeffs": last_b,
            "E": last_E,
            "z_nodes": z_nodes,
            "b_interval": self.b,
            "m": self.m,
            "n": self.n,
        }

    # --------------------------------------------------------
    # Проверка ошибки на сетке по z in [0,1]
    # --------------------------------------------------------
    def max_error_S(self, a_coeffs, b_coeffs, grid_size=20000):
        max_err = mp.mpf('0')
        argmax_z = mp.mpf('0')

        for i in range(grid_size):
            z = mp.mpf(i) / (grid_size - 1)
            e = abs(self.error_on_z(z, a_coeffs, b_coeffs))
            if e > max_err:
                max_err = e
                argmax_z = z

        return max_err, argmax_z

    # --------------------------------------------------------
    # Проверка ошибки уже у H0(x) на x in [0, sqrt(b)]
    # --------------------------------------------------------
    def max_error_H0(self, a_coeffs, b_coeffs, grid_size=20000):
        xmax = mp.sqrt(self.b)
        max_err = mp.mpf('0')
        argmax_x = mp.mpf('0')

        for i in range(grid_size):
            x = xmax * i / (grid_size - 1)
            approx = self.eval_h0(x, a_coeffs, b_coeffs)
            exact = mp.struveh(0, x)
            e = abs(exact - approx)
            if e > max_err:
                max_err = e
                argmax_x = x

        return max_err, argmax_x

    # --------------------------------------------------------
    # Проверка знаменателя на [0,1]
    # --------------------------------------------------------
    def min_abs_denominator(self, b_coeffs, grid_size=20000):
        min_abs_q = mp.inf
        argmin_z = mp.mpf('0')

        for i in range(grid_size):
            z = mp.mpf(i) / (grid_size - 1)

            # Q(z) = 1 + b1 z + ...
            q = mp.mpf('1')
            zp = z
            for c in b_coeffs:
                q += c * zp
                zp *= z

            aq = abs(q)
            if aq < min_abs_q:
                min_abs_q = aq
                argmin_z = z

        return min_abs_q, argmin_z

    # --------------------------------------------------------
    # Красивый вывод коэффициентов
    # --------------------------------------------------------
    @staticmethod
    def print_coeffs(result, digits=40):
        print("P(z) coefficients:")
        for i, c in enumerate(result["a_coeffs"]):
            print(f"  a[{i}] = {mp.nstr(c, digits)}")

        print("\nQ(z) coefficients, where Q(z)=1+b1 z+...:")
        for j, c in enumerate(result["b_coeffs"], start=1):
            print(f"  b[{j}] = {mp.nstr(c, digits)}")


# ============================================================
# Утилита: перевести коэффициенты из z=t/b к t=x^2
#
# Если
#   R(z)=sum a_k z^k / (1 + sum b_k z^k),   z=t/b
#
# то
#   R(t/b)=P_t(t)/Q_t(t)
#
# где коэффициенты по t:
#   a_k^(t) = a_k / b^k
#   b_k^(t) = b_k / b^k
# ============================================================
def convert_z_coeffs_to_t_coeffs(a_coeffs_z, b_coeffs_z, b_interval):
    b_interval = mp.mpf(b_interval)

    a_t = []
    for k, c in enumerate(a_coeffs_z):
        a_t.append(c / (b_interval ** k))

    b_t = []
    for k, c in enumerate(b_coeffs_z, start=1):
        b_t.append(c / (b_interval ** k))

    return a_t, b_t


# ============================================================
# Пример использования
# ============================================================
if __name__ == "__main__":
    # Хотим аппроксимировать на t in [0, 4]
    # Это соответствует x in [0, 2]
    b_interval = mp.mpf('4.0')

    # Степени рациональной функции для S(t)
    m, n = 4, 4

    remez = StruveH0Remez(m=m, n=n, b_interval=b_interval)

    result = remez.fit(max_iter=12, grid_size=8000, verbose=True)

    print("\n=== Coefficients in z=t/b ===")
    remez.print_coeffs(result, digits=30)

    a_z = result["a_coeffs"]
    b_z = result["b_coeffs"]

    # Ошибка у S
    max_err_S, where_z = remez.max_error_S(a_z, b_z, grid_size=20000)
    print("\nmax |S(b z)-R(z)| =", mp.nstr(max_err_S, 20), "at z =", mp.nstr(where_z, 20))

    # Ошибка у H0
    max_err_H0, where_x = remez.max_error_H0(a_z, b_z, grid_size=20000)
    print("max |H0(x)-H0_approx(x)| =", mp.nstr(max_err_H0, 20), "at x =", mp.nstr(where_x, 20))

    # Проверка знаменателя
    min_abs_q, where_q = remez.min_abs_denominator(b_z, grid_size=20000)
    print("min |Q(z)| on [0,1] =", mp.nstr(min_abs_q, 20), "at z =", mp.nstr(where_q, 20))

    # Коэффициенты в переменной t=x^2
    a_t, b_t = convert_z_coeffs_to_t_coeffs(a_z, b_z, b_interval)

    print("\n=== Coefficients in t=x^2 ===")
    print("R(t) = P(t)/Q(t),  Q(0)=1")
    print("P(t):")
    for i, c in enumerate(a_t):
        print(f"  A[{i}] = {mp.nstr(c, 30)}")
    print("Q(t)=1 + ...:")
    for j, c in enumerate(b_t, start=1):
        print(f"  B[{j}] = {mp.nstr(c, 30)}")

    # Небольшая демонстрация
    print("\n=== Sample values ===")
    for x in [mp.mpf('0.0'), mp.mpf('0.25'), mp.mpf('0.5'), mp.mpf('1.0'), mp.mpf('1.5'), mp.mpf('2.0')]:
        approx = remez.eval_h0(x, a_z, b_z)
        exact = mp.struveh(0, x)
        err = exact - approx
        print(
            f"x={mp.nstr(x, 8)}  "
            f"exact={mp.nstr(exact, 20)}  "
            f"approx={mp.nstr(approx, 20)}  "
            f"err={mp.nstr(err, 8)}"
        )