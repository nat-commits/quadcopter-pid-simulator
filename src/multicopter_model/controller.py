import numpy as np
import multicopter_model.constants as cs
from multicopter_model.constants import FlightMode, States 
from multicopter_model.pid import PID

class QuadCopterController:
    def __init__(self):
        self.target_x = 0
        self.target_y = 0
        self.target_z = 5.0
        self.target_yaw = 0
        
        self.position_controller_x = PID()
        self.position_controller_y = PID()
        self.position_controller_z = PID()

        self.velocity_controller_x = PID()
        self.velocity_controller_y = PID()
        self.velocity_controller_z = PID()

        self.roll_controller = PID()
        self.pitch_controller = PID()
        self.yaw_controller = PID()

        self.roll_rate_controller = PID()
        self.pitch_rate_controller = PID()
        self.yaw_rate_controller = PID()

        # --- БЕЗОПАСНЫЙ ТЮНИНГ (Демпфирование раскачки) ---
        
        # Контур положения по X, Y (скорость не более 1.0 м/с для аккуратного движения)
        for pid in [self.position_controller_x, self.position_controller_y]:
            pid.set_pid_gains(0.5, 0.0, 0.1)
            pid.set_saturation_limit(-1.0, 1.0)
            
        # Контур положения по Z (вертикальный подъем не более 1.0 м/с)
        self.position_controller_z.set_pid_gains(0.8, 0.0, 0.2)
        self.position_controller_z.set_saturation_limit(-1.0, 1.0)

        # Контур скорости по X, Y (ЗАДАЕТ НАКЛОН КОРПУСА: жестко ограничиваем до 0.1 рад ~ 5-6 градусов)
        for pid in [self.velocity_controller_x, self.velocity_controller_y]:
            pid.set_pid_gains(0.2, 0.0, 0.02)
            pid.set_saturation_limit(-0.1, 0.1) 
        
        # Контур скорости по Z (управление высотой)
        self.velocity_controller_z.set_pid_gains(20.0, 1.0, 10.0)
        self.velocity_controller_z.set_saturation_limit(-10.0, 30.0)

        # Контур углов (удержание горизонта)
        for pid in [self.roll_controller, self.pitch_controller]:
            pid.set_pid_gains(2.0, 0.0, 0.1)
            pid.set_saturation_limit(-1.0, 1.0)
        self.yaw_controller.set_pid_gains(1.0, 0.0, 0.1)
        self.yaw_controller.set_saturation_limit(-0.5, 0.5)

        # Контур угловых скоростей (УМЕНЬШАЕМ Gains в 5 раз, чтобы убрать петли БЛА)
        for pid in [self.roll_rate_controller, self.pitch_rate_controller]:
            pid.set_pid_gains(1.5, 0.0, 0.2)
            pid.set_saturation_limit(-10.0, 10.0)
        self.yaw_rate_controller.set_pid_gains(1.0, 0.0, 0.1)
        self.yaw_rate_controller.set_saturation_limit(-5.0, 5.0)

        # Маршрут из точек [X, Y, Z, Yaw]
        self._mission = [[0.0, 0.0, 4.0, 0.0], [4.0, 4.0, 4.0, 0.0], [0.0, 4.0, 4.0, 0.0]]
        self._current_mission_index = 0

    def set_target_position(self, x, y, z, yaw):
        self.target_x = x
        self.target_y = y
        self.target_z = z
        self.target_yaw = yaw

    def update(self, state_vector, dt) -> np.ndarray:
        st = np.ravel(state_vector)
        curr_x, curr_y, curr_z = st[0], st[1], st[2]
        curr_roll, curr_pitch, curr_yaw = st[3], st[4], st[5]
        curr_vx, curr_vy, curr_vz = st[6], st[7], st[8]
        curr_p, curr_q, curr_r = st[9], st[10], st[11]

        # 1. Смена путевых точек
        target = self._mission[self._current_mission_index]
        self.target_x, self.target_y, self.target_z, self.target_yaw = target[0], target[1], target[2], target[3]
        
        distance = np.sqrt((self.target_x - curr_x)**2 + (self.target_y - curr_y)**2 + (self.target_z - curr_z)**2)
        if distance < 0.5 and self._current_mission_index < len(self._mission) - 1:
            self._current_mission_index += 1

        # 2. Позиционный контур
        target_vx = self.position_controller_x.update(curr_x, self.target_x, dt)
        target_vy = self.position_controller_y.update(curr_y, self.target_y, dt)
        target_vz = self.position_controller_z.update(curr_z, self.target_z, dt)

        # 3. Скоростной контур
        cmd_ax = self.velocity_controller_x.update(curr_vx, target_vx, dt)
        cmd_ay = self.velocity_controller_y.update(curr_vy, target_vy, dt)
        cmd_az = self.velocity_controller_z.update(curr_vz, target_vz, dt)

        # Базовая компенсация силы тяжести (~14.7Н при массе 1.5кг) + добавка регулятора
        cmd_trust = 14.715 + cmd_az

        # Перевод ускорений в связанные углы с учетом Yaw
        R_yaw = self._rotation2d(curr_yaw)
        rotated_acc = R_yaw @ np.array([[cmd_ax], [cmd_ay]])
        
        target_roll = -float(rotated_acc[1])
        target_pitch = float(rotated_acc[0])
        
        # 4. Угловой контур положения
        target_roll_rate = self.roll_controller.update(curr_roll, target_roll, dt)
        target_pitch_rate = self.pitch_controller.update(curr_pitch, target_pitch, dt)
        target_yaw_rate = self.yaw_controller.update(curr_yaw, self.target_yaw, dt)

        # 5. Контур угловых скоростей
        cmd_roll = self.roll_rate_controller.update(curr_p, target_roll_rate, dt)
        cmd_pitch = self.pitch_rate_controller.update(curr_q, target_pitch_rate, dt)
        cmd_yaw = self.yaw_rate_controller.update(curr_r, target_yaw_rate, dt)

        u = self._mixer(cmd_trust, cmd_roll, cmd_pitch, cmd_yaw)
        return u

    def _mixer(self, cmd_trust, cmd_roll, cmd_pitch, cmd_yaw) -> np.ndarray:
        u_1 = cmd_trust + cmd_pitch + cmd_yaw
        u_2 = cmd_trust - cmd_roll - cmd_yaw
        u_3 = cmd_trust - cmd_pitch + cmd_yaw
        u_4 = cmd_trust + cmd_roll - cmd_yaw
        return np.clip(np.array([[u_1], [u_2], [u_3], [u_4]]), 0.0, 500.0)

    def _rotation2d(self, theta):
        return np.array([[np.cos(theta), -np.sin(theta)],
                         [np.sin(theta), np.cos(theta)]])
