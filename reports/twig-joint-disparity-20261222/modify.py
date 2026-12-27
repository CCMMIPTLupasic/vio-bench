from pathlib import Path
src=Path('tools/native_joint/joint_packet.py')
s=src.read_text()
s=s.replace('*, normal_out=None):','*, normal_out=None, model=None):').replace('    h = H.reshape(-1, 10)\n    x = np.zeros(10)','''    if model is not None:
        r, H, prior, rhs = model.augment(packet, rows, K, T, gain, noise, r, H, prior, rhs)
    h = H.reshape(-1, H.shape[-1])
    x = np.zeros(h.shape[1])''')
s=s.replace('        normal_out[:] = normal','''        if model is None:
            normal_out[:] = normal
        else:
            model.marginalize(x, normal, normal_out)
            x = x[:10]''')
s=s.replace('        self.scores = np.zeros(2)','        self.model = None\n        self.scores = np.zeros(2)')
s=s.replace('            alt = bridge(packet, gyro)','''            if self.model is not None:
                rows = self.model.predict(rows, K)
            alt = bridge(packet, gyro)''')
s=s.replace('normal_out=self.normal)','normal_out=self.normal, model=self.model)').replace('                    x = dx','''                    if self.model is not None:
                        self.model.accept()
                    x = dx''')
src.write_text(s)
