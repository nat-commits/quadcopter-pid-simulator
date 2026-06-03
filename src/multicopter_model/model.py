import numpy as np

class QuadCopterModel:
	def __init__(self, inertia, mass: float, trust_coef: float, drag_coef: float, arm_length: float):
		self._inertia = inertia
		self._inertia_inv = np.linalg.inv(inertia)
		self._mass = mass
		self._trust_coef = trust_coef
		self._drag_coef = drag_coef
		self._arm_length = arm_length
		self._g = np.array([[0.0], [0.0], [-9.81]])
		# Инициализируем вектор состояния как строгий двумерный столбец (12, 1)
		self._state_vector = np.zeros((12, 1))

	@property
	def state_vector(self):
		return self._state_vector

	@state_vector.setter
	def state_vector(self, value):
		if isinstance(value, (int, float)):
			self._state_vector.fill(value)
		else:
			# Приводим к форме столбца (12, 1)
			self._state_vector = np.array(value).reshape(12, 1)

	def update_state(self, u, dt: float) -> None:
		lin_acc, ang_acc = self._func_right(u)
		self._integrate(lin_acc, ang_acc, dt)

	def _integrate(self, linear_acceleration, angular_acceleration, dt: float):
		self.state_vector[6:9] += linear_acceleration * dt
		self.state_vector[0:3] += self.state_vector[6:9] * dt
		self.state_vector[9:12] += angular_acceleration * dt
		self.state_vector[3:6] += self.state_vector[9:12] * dt

	def _func_right(self, u):
		u_flat = np.ravel(u)
		w1, w2, w3, w4 = u_flat[0], u_flat[1], u_flat[2], u_flat[3]

		# Линейная зависимость тяги от управляющего сигнала
		f1 = w1 * 1.0
		f2 = w2 * 1.0
		f3 = w3 * 1.0
		f4 = w4 * 1.0

		total_thrust = float(f1 + f2 + f3 + f4)
		thrust_body = np.array([[0.0], [0.0], [total_thrust]])

		# Безопасное извлечение углов через .item()
		roll = self._state_vector[3].item()
		pitch = self._state_vector[4].item()
		yaw = self._state_vector[5].item()

		R = self._rotation_matrix_3d(pitch, roll, yaw)

		# Полноценная физика с матрицей поворота (связная СК -> земная СК через R.T)
		linear_acceleration = (R.T @ thrust_body) / self._mass + self._g

		# Моменты сил для конфигурации «+»
		torque_roll = self._arm_length * (f4 - f2)
		torque_pitch = self._arm_length * (f1 - f3)
		torque_yaw = self._drag_coef * (w1 - w2 + w3 - w4)

		moments = np.array([[torque_roll], [torque_pitch], [torque_yaw]])
		
		# Извлекаем угловые скорости как столбец (3, 1)
		omega = self._state_vector[9:12].reshape(3, 1)

		# Уравнение Эйлера с учетом гироскопического момента
		inertial_gyro = np.cross(omega, self._inertia @ omega, axis=0).reshape(3, 1)
		angular_acceleration = self._inertia_inv @ (moments - inertial_gyro)

		return linear_acceleration, angular_acceleration

	def _rotation_matrix_3d(self, pitch, roll, yaw):
		R_x = np.array([[1.0, 0.0, 0.0],
						[0.0, np.cos(roll), np.sin(roll)],
						[0.0, -np.sin(roll), np.cos(roll)]])
						
		R_y = np.array([[np.cos(pitch), 0.0, -np.sin(pitch)],
						[0.0, 1.0, 0.0],
						[np.sin(pitch), 0.0, np.cos(pitch)]])
						
		R_z = np.array([[np.cos(yaw), np.sin(yaw), 0.0],
						[-np.sin(yaw), np.cos(yaw), 0.0],
						[0.0, 0.0, 1.0]])
						
		return R_x @ R_y @ R_z
