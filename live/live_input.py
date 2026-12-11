"""Stream native TideSense FSIN pairs plus IIO samples into the hybrid RTAB runner."""
import argparse
import os
import secrets
import socket
import struct
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ROOT = REPO.parents[1]
sys.path.insert(0, str(HERE/'deps'))
from board import connect
from tide_calibration import schurvins

IMU = struct.Struct('<q6d')
CAM = struct.Struct('<4I3Q4I')


def prepare(cal, out):
    chain = yaml.safe_load((cal/'dataset-camchain-imucam.yaml').read_text())
    imu = yaml.safe_load((cal/'dataset-imu.yaml').read_text())
    converted, shifts = schurvins.convert(chain, imu)
    cfg = yaml.safe_load((REPO/'config/euroc_hybrid_default.yaml').read_text())
    K, D = [], []
    for i in range(2):
        cam = chain[f'cam{i}']
        if cam['resolution'] != [640, 400] or cam['distortion_model'] != 'equidistant':
            raise ValueError('Expected TideSense raw 640x400 equidistant calibration')
        fx,fy,cx,cy = cam['intrinsics']
        if i == 0:
            cx,cy = 639-cx,399-cy
        K.append(np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]]))
        D.append(np.array(cam['distortion_coeffs']))
    half = np.diag([-1.,-1.,1.])
    rel = np.array(chain['cam1']['T_cn_cnm1'])
    rect = cv.fisheye.stereoRectify(K[0],D[0],K[1],D[1],(640,400),rel[:3,:3]@half,rel[:3,3],
                                    flags=cv.CALIB_ZERO_DISPARITY,balance=0.)
    maps = []
    for i,side in enumerate(('left','right')):
        P = rect[i+2]
        x,y = cv.fisheye.initUndistortRectifyMap(K[i],D[i],rect[i],P,(640,400),cv.CV_32FC1)
        if i == 0:
            x,y = 639-x,399-y
        maps.append(cv.convertMaps(x,y,cv.CV_16SC2))
        rot = np.eye(4)
        rot[:3,:3] = rect[i] @ (half if i==0 else np.eye(3))
        t_b_rect = np.linalg.inv(rot @ np.array(chain[f'cam{i}']['T_cam_imu']))
        cfg['rig'][f't_b_c{i}'] = t_b_rect.flatten().tolist()
        cfg['rig'][side] = dict(model='pinhole_radtan',width=640,height=400,fx=float(P[0,0]),fy=float(P[1,1]),
                                cx=float(P[0,2]),cy=float(P[1,2]),distortion=[0.,0.,0.,0.])
    cfg['rig']['cam_imu_time_offset_s'] = shifts[0]
    cfg['imu'] = {k: imu['imu0'][v] for k,v in [('nominal_rate_hz','update_rate'),('gyro_noise_density','gyroscope_noise_density'),
        ('accel_noise_density','accelerometer_noise_density'),('gyro_random_walk','gyroscope_random_walk'),
        ('accel_random_walk','accelerometer_random_walk')]}
    (out/'tidesense_hybrid_default.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    params = converted['imu_params']
    return maps, round(shifts[0]*1e9), [np.array(params[k]) for k in ('accel_inverse_matrix','gyro_inverse_matrix','gyro_accel_matrix')]


def read_exact(reader, n):
    data = reader.read(n)
    if len(data) != n:
        raise EOFError('TideSense stream closed')
    return data


def run(cal, out, board_binary, model):
    cv.setNumThreads(2)
    maps, shift, (ma,mg,ga) = prepare(cal,out)
    tap = os.environ.get("R680_DEPTH_PACKET")
    staging = tap + ".next" if tap else None
    host=os.environ.get('TIDESENSE_LOCAL_HOST', '192.168.123.100')
    token=secrets.token_hex(16)
    with connect() as ssh, socket.socket() as server, ssh.open_sftp() as sftp:
        remote = '/tmp/r680-cap-'+token[:10]
        sftp.put(str(board_binary),remote)
        sftp.chmod(remote,0o700)
        server.bind((host,0))
        server.listen(1)
        server.settimeout(15)
        _,stdout,_ = ssh.exec_command(f'PATH=/usr/sbin:/usr/bin:/sbin:/bin exec {remote} {host} {server.getsockname()[1]} {token} >/dev/null')
        conn,_ = server.accept()
        with conn, conn.makefile('rb') as reader:
            conn.settimeout(12)
            if read_exact(reader,32)!=token.encode():
                raise RuntimeError('sensor session mismatch')
            for _ in range(8):
                conn.sendall(b'1')
                read_exact(reader,8)
            pending=deque()
            cv_ready=threading.Condition()
            latest=None
            error=None
            def receive():
                nonlocal latest,error
                try:
                    while True:
                        h=CAM.unpack(read_exact(reader,56))
                        n=struct.unpack('<I',read_exact(reader,4))[0]
                        if h[:4]!=(0x54444341,1,640,400) or h[9]!=1 or n>3000:
                            raise ValueError('Invalid FSIN packet')
                        imu_bytes=read_exact(reader,n*56)
                        imu=list(IMU.iter_unpack(imu_bytes))
                        pixels=read_exact(reader,512000)
                        if tap:
                            with open(staging, 'wb') as shared:
                                shared.write(CAM.pack(*h))
                                shared.write(struct.pack('<I',n))
                                shared.write(imu_bytes)
                                shared.write(pixels)
                            os.replace(staging,tap)
                        with cv_ready:
                            pending.extend(imu)
                            if len(pending)>20000:
                                raise RuntimeError('IMU stream exceeded processing capacity')
                            latest=(h[4],h[5],pixels)
                            cv_ready.notify()
                except Exception as exc:
                    with cv_ready:
                        error=exc
                        cv_ready.notify()
            threading.Thread(target=receive,daemon=True).start()
            env=os.environ.copy()
            env['LD_LIBRARY_PATH']=f'/opt/ros/humble/lib/aarch64-linux-gnu:/opt/ros/humble/lib:{ROOT}/third_party/ort/lib:'+env.get('LD_LIBRARY_PATH','')
            with subprocess.Popen([str(ROOT/'build/vio/live_runner'),str(out/'tidesense_hybrid_default.yaml'),str(model),str(out)],
                                  stdin=subprocess.PIPE,env=env) as runner:
                last=-1
                diag_seconds=float(os.environ.get('R680_DIAG_SECONDS','0'))
                recording=(out/'sensor.packets').open('wb') if diag_seconds>0 else None
                first_stamp=None
                try:
                    while True:
                        with cv_ready:
                            cv_ready.wait_for(lambda:error or (latest and latest[0]!=last))
                            if error: raise error
                            last,ts,pixels=latest
                            samples=[]
                            while pending and pending[0][0]<=ts+shift:
                                samples.append(pending.popleft())
                        packet=bytearray(struct.pack('<qI',ts,len(samples)))
                        for s in samples:
                            a=ma@s[4:7]
                            w=mg@s[1:4]+ga@a
                            packet.extend(IMU.pack(s[0],*w,*a))
                        for im,mp in zip(np.frombuffer(pixels,np.uint8).reshape(2,400,640),maps):
                            packet.extend(cv.remap(im,*mp,cv.INTER_LINEAR).tobytes())
                        if recording is not None:
                            if first_stamp is None:
                                first_stamp=ts
                            if ts-first_stamp < diag_seconds*1e9:
                                recording.write(packet)
                            else:
                                recording.close()
                                recording=None
                        runner.stdin.write(packet)
                        runner.stdin.flush()
                finally:
                    if recording is not None:
                        recording.close()
                    conn.shutdown(socket.SHUT_RDWR)
                    runner.stdin.close()
                    sftp.remove(remote)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for arg in ('cal','output','board_binary','model'):
        ap.add_argument(arg,type=Path)
    args=ap.parse_args()
    run(args.cal,args.output,args.board_binary,args.model)
