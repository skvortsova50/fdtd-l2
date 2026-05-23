import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


class FDTD2D_TMz:
    """
    2D FDTD для TMz хвиль (Ez, Hx, Hy)
    Дифракція на щілині
    """

    def __init__(self, Nx=200, Ny=200, dx=1e-3, dy=1e-3, Nt=600):

        # -----------------------------
        # Параметри
        # -----------------------------
        self.Nx = Nx
        self.Ny = Ny
        self.dx = dx
        self.dy = dy
        self.Nt = Nt

        S = 1

        self.dt = S / np.sqrt((1/dx**2) + (1/dy**2))

        self.Sx = self.dt / self.dx
        self.Sy = self.dt / self.dy

        # -----------------------------
        # Поля
        # -----------------------------
        self.Ez = np.zeros((Nx, Ny))

        self.Hx = np.zeros((Nx, Ny - 1))
        self.Hy = np.zeros((Nx - 1, Ny))

        self.Ez_prev = np.zeros_like(self.Ez)

        # -----------------------------
        # Екран зі щілиною
        # -----------------------------
        self.screen_x = Nx // 2

        self.slit_width = 30

        self.slit_start = Ny // 2 - self.slit_width // 2
        self.slit_end = Ny // 2 + self.slit_width // 2

        # -----------------------------
        # Профіль поля
        # -----------------------------
        self.profile = None

    # -------------------------------------------------
    # Гармонічне джерело
    # -------------------------------------------------

    def Jz(self, n):

        f = 0.03

        return np.sin(2 * np.pi * f * n)

    # -------------------------------------------------
    # Оновлення H
    # -------------------------------------------------

    def update_H(self):

        self.Hx -= self.Sy * (
            self.Ez[:, 1:] - self.Ez[:, :-1]
        )

        self.Hy += self.Sx * (
            self.Ez[1:, :] - self.Ez[:-1, :]
        )

    # -------------------------------------------------
    # Оновлення E
    # -------------------------------------------------

    def update_E(self):

        curl_H = (
            (self.Hy[1:, 1:-1] - self.Hy[:-1, 1:-1]) / self.dx
            -
            (self.Hx[1:-1, 1:] - self.Hx[1:-1, :-1]) / self.dy
        )

        self.Ez[1:-1, 1:-1] += self.dt * curl_H

    # -------------------------------------------------
    # Mur ABC
    # -------------------------------------------------

    def apply_mur_abc(self):

        cx = (self.Sx - 1) / (self.Sx + 1)
        cy = (self.Sy - 1) / (self.Sy + 1)

        # left
        self.Ez[0, 1:-1] = (
            self.Ez_prev[1, 1:-1]
            + cx * (
                self.Ez[1, 1:-1]
                - self.Ez_prev[0, 1:-1]
            )
        )

        # right
        self.Ez[-1, 1:-1] = (
            self.Ez_prev[-2, 1:-1]
            + cx * (
                self.Ez[-2, 1:-1]
                - self.Ez_prev[-1, 1:-1]
            )
        )

        # bottom
        self.Ez[1:-1, 0] = (
            self.Ez_prev[1:-1, 1]
            + cy * (
                self.Ez[1:-1, 1]
                - self.Ez_prev[1:-1, 0]
            )
        )

        # top
        self.Ez[1:-1, -1] = (
            self.Ez_prev[1:-1, -2]
            + cy * (
                self.Ez[1:-1, -2]
                - self.Ez_prev[1:-1, -1]
            )
        )

        # кути
        self.Ez[0, 0] = self.Ez[1, 1]
        self.Ez[0, -1] = self.Ez[1, -2]
        self.Ez[-1, 0] = self.Ez[-2, 1]
        self.Ez[-1, -1] = self.Ez[-2, -2]

    # -------------------------------------------------
    # PEC екран зі щілиною
    # -------------------------------------------------

    def apply_screen(self):

        for j in range(self.Ny):

            # все крім щілини = PEC

            if not (self.slit_start <= j <= self.slit_end):

                self.Ez[self.screen_x, j] = 0

    # -------------------------------------------------
    # Плоске гармонічне джерело
    # -------------------------------------------------

    def source(self, n):

        value = self.Jz(n)

        # вертикальна лінія

        self.Ez[10, 10:self.Ny - 10] += 0.05 * value

    # -------------------------------------------------
    # Один крок
    # -------------------------------------------------

    def step(self, n):

        self.Ez_prev[:, :] = self.Ez

        self.update_H()

        self.update_E()

        self.apply_mur_abc()

        self.apply_screen()

        self.source(n)

        # запис профілю після щілини

        self.profile = (
                self.Ez[self.screen_x + 40, :] ** 2
            )

    # -------------------------------------------------
    # Анімація
    # -------------------------------------------------

    def animate(self):

        fig, ax = plt.subplots()

        im = ax.imshow(
            self.Ez.T,
            cmap="RdBu_r",
            origin="lower",
            vmin=-1,
            vmax=1
        )

        plt.colorbar(im, ax=ax)

        ax.set_title("Дифракція на щілині")

        def update(n):

            self.step(n)

            im.set_array(10 * self.Ez.T)

            ax.set_title(f"n = {n}")

            return [im]

        ani = animation.FuncAnimation(
            fig,
            update,
            frames=self.Nt,
            interval=20
        )

        plt.show()

        # -----------------------------------
        # Порівняння з sinc²
        # -----------------------------------

        y = np.arange(self.Ny)

        if self.profile is None:
            return

        profile = self.profile / np.max(self.profile)

        x = np.linspace(-10, 10, self.Ny)

        theory = np.sinc(x) ** 2

        theory /= np.max(theory)

        plt.figure(figsize=(8, 5))

        plt.plot(y, profile, label="FDTD")

        plt.plot(
            y,
            theory,
            '--',
            label="sinc²"
        )

        plt.xlabel("y")

        plt.ylabel("Intensity")

        plt.title("Порівняння з sinc²")

        plt.legend()

        plt.grid()

        plt.show()


# =====================================================
# ЗАПУСК
# =====================================================

if __name__ == "__main__":

    sim = FDTD2D_TMz(
        Nx=200,
        Ny=200,
        Nt=700
    )

    sim.animate()
