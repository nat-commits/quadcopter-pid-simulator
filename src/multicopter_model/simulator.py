import socket 
import struct
import time as tm
import numpy as np
from multicopter_model.model import QuadCopterModel
from multicopter_model.controller import QuadCopterController

class Simulator:
    def __init__(self, controller: QuadCopterController, model: QuadCopterModel, dt):
        self.controller = controller
        self.model = model
        self.dt = dt
        self.time = 0
        self._host = '127.0.0.1'
        self._port = 12346
        self.addr = (self._host, self._port)
        self.udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        
        # Сделаем крошечный начальный отрыв от земли (0.01м), чтобы избежать сингулярностей в физике
        self.model.state_vector[2] = 0.01

    def run(self):  
        while True:
            state = self.model.state_vector
            u = self.controller.update(state, self.dt)
            self.model.update_state(u, self.dt)
            self._send_pose_data(state)
            self.time += self.dt
            tm.sleep(self.dt)

    def _send_pose_data(self, state):
        # Извлекаем чистые Python-числа из NumPy массива через .item()
        st = state.flatten()
        data = bytearray(struct.pack("ddddddddddddd", 
                                     st[0].item(), st[1].item(), st[2].item(), 
                                     st[3].item(), st[4].item(), st[5].item(), 
                                     st[6].item(), st[7].item(), st[8].item(), 
                                     st[9].item(), st[10].item(), st[11].item(), 
                                     float(self.dt)))
        self.udp_socket.sendto(data, self.addr)
