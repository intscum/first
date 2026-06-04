import base64
import cv2
import numpy as np
import os
from hong_atom_bridge.communication import rpc_pipe

def init_rpc_pipe(service_id):
    rpc_client_pipe = rpc_pipe.RPCPipe(service_id, "client")
    return rpc_client_pipe


class ReplayClient:
    def __init__(self, service_id="replay_service",debug=False):
        self.client_pipe = init_rpc_pipe(service_id)
        self.debug = debug
        if self.debug:
            self.debug_frames_dir = "./debug_frames"
            os.makedirs(self.debug_frames_dir, exist_ok=True)

    
    def infer(self):
        response = self.client_pipe.invoke("infer", {"input": "give me next step action"})
        if response.get("status") == "ok":
            print("response: OK")       
            action = response.get("action")
            curr_episode_index = response.get("curr_episode_index")
            curr_frame_index = response.get("curr_frame_index")
            obs_img_b64 = response.get("obs_img_b64")
            print("curr_episode_index:", curr_episode_index)
            if obs_img_b64:
                    obs_img_bytes = base64.b64decode(obs_img_b64)
                    obs_img_arr = np.frombuffer(obs_img_bytes, dtype=np.uint8)
                    decoded_obs_img = cv2.imdecode(obs_img_arr, cv2.IMREAD_COLOR)
                    if self.debug:
                        save_path = f"{self.debug_frames_dir}/frame_step_{curr_frame_index}.jpg"
                        cv2.imwrite(save_path, decoded_obs_img)


                    output = {
                        "image": decoded_obs_img,
                        "arm_q": action[:14],
                        "hand_state": action[14:],
                    }
            else:
                output = None
        return output



class ModelClient:
    def __init__(self, service_id="vla_model_infer_service",debug=False):
        self.client_pipe = init_rpc_pipe(service_id)
        self.debug = debug
        if self.debug:
            self.debug_frames_dir = "./debug_frames"
            os.makedirs(self.debug_frames_dir, exist_ok=True)
    
    def reset_server_buffer(self):
        '''
            清空服务器端的历史数据缓存
        '''
        payload = {
            "reset_buffer": True
        }
        response = self.client_pipe.invoke("infer", payload)
        if response.get("status") == "ok":
            print("reset server buffer: OK")
        else:            
            print("reset server buffer: Failed")
    
    def infer(self, step,joints_state,obs_img,task,robot_type):
        _, obs_img_b64 = cv2.imencode(".png", obs_img)
        obs_img_b64 = base64.b64encode(obs_img_b64).decode("utf-8")
        response = self.client_pipe.invoke("infer", {"step": step,
                                                      "joints_state": joints_state,
                                                      "obs_img_b64": obs_img_b64,
                                                      "task": task,
                                                      "robot_type": robot_type})
      
        action = response.get("action")
        if self.debug:
            print("action:", action)
            np.savetxt(f"{self.debug_frames_dir}/action.txt", action, fmt="%.6f")

        return action  



if __name__ == "__main__":
    replay = False
    if replay is True:
        model_client = ReplayClient(debug=True)
        output = model_client.infer()
        if output is not None:
            img = output["image"]
            arm_q = output["arm_q"]
            hand_state = output["hand_state"]
            print("arm_q:", arm_q)
            print("hand_state:", hand_state)
    else:
        obs_img_np = np.zeros((720, 1280, 3), dtype=np.uint8)
        model_client = ModelClient(debug=False)
        action = model_client.infer(step=0,joints_state=[0.5]*26,obs_img=obs_img_np,task="right arm grasps the bottle of blue cap on the white table",robot_type="Unitree_G1_Inspire_HeadOnly")
        print("action:", action,len(action))