import numpy as np
import math
from planner.plannerBase import PlannerBase
from utils.observation import Observation

class PurePursuitPlanner(PlannerBase):
    def __init__(self):
        super().__init__()
        # ================= 1. 打榜舒适性限幅 (常规驾驶使用) =================
        self.acc_limit = 2.8
        self.dec_limit = -2.8
        self.max_jerk = 5.0
        
        # ================= 2. 物理极限 (紧急保命时无视舒适度) =================
        self.phys_max_acc = 8.0     # 满油门逃生 (不能超过9.8)
        self.phys_max_dec = -8.0    # 一脚踩死刹车 (不能超过9.8)
        
        # ================= 3. functions.py 动力学校验边界 =================
        self.SYS_ACC_LIMIT = 9.8         # m/s^2
        self.SYS_JERK_LIMIT = 49.0       # m/s^3
        self.SYS_ROT_LIMIT = 0.699       # rad
        self.SYS_ROT_RATE_LIMIT = 1.397  # rad/s

        # ================= 4. 紧急避险参数 =================
        self.emergency_ttc_front = 2.5 
        self.emergency_ttc_rear = 2.5  
        self.emergency_state = "NORMAL"
        self.emergency_target_lane = -1

        # ================= 5. 横向与导航参数 =================
        self.wheelbase = 2.8          
        self.lookahead_base = 5.0     
        self.lookahead_gain = 0.8     
        self.max_steer_rate = 0.3     
        
        self.target_speed = 20.0      
        self.static_safe_dist = 5.0   
        self.time_gap = 1.5           
        
        # ================= 6. 状态缓存 =================
        self.global_lanes = []
        self.destination = None
        self.current_lane_idx = -1
        self.last_acc = 0.0
        self.last_rotate = 0.0
        self.dt = 0.1                 

    def init(self, scenario_dict: dict) -> None:
        print("================= PurePursuit V6.1 (严格动力学校验版) =================")
        target_pos = scenario_dict['task_info']['targetPos'][0]
        self.destination = np.array([target_pos[0], target_pos[1]])
        self.dt = scenario_dict['task_info'].get('dt', 0.1) 
        
        from utils.opendrive2discretenet import parse_opendrive
        xodr_path = scenario_dict['source_file']['xodr']
        road_network = parse_opendrive(xodr_path)
        
        lanes = road_network.discretelanes
        lane_list = list(lanes.values()) if isinstance(lanes, dict) else lanes
        
        for lane in lane_list:
            pts = getattr(lane, 'center_vertices', [])
            if len(pts) == 0: pts = getattr(lane, '_center_vertices', [])
            if len(pts) > 0: self.global_lanes.append(np.array(pts))
                
        print(f"载入 {len(self.global_lanes)} 条真实车道。底层防火墙已启动。")
        print("=======================================================================")

    def act(self, observation: Observation) -> list:
        ego = observation.ego_info

        # 1. 终点判定
        dist_to_dest = math.hypot(ego.x - self.destination[0], ego.y - self.destination[1])
        if dist_to_dest < 3.0:
            target_acc, target_rotate = self._apply_comfort_filter(-1.0 * ego.v, 0.0)
            return self._apply_physics_limits(target_acc, target_rotate, ego.v)

        # 2. OBB 包围盒精细扫描
        front_dist, front_v, rear_dist, rear_v, surrounding_objs = self._scan_surroundings_obb(observation, ego)

        # 3. 【最高优先级】紧急避险系统接管
        emergency_action = self._check_emergency_avoidance(ego, front_dist, front_v, rear_dist, rear_v, surrounding_objs)
        if emergency_action is not None:
            print(f"[ALARM] 触发紧急状态: {emergency_action[2]} | 请求加速度: {emergency_action[0]:.1f}")
            # 紧急状态下绕过舒适度滤波，但【必须】经过最后的动力学防火墙校验！
            return self._apply_physics_limits(emergency_action[0], emergency_action[1], ego.v)

        # 4. 常规核心计算
        self.emergency_state = "NORMAL" 
        target_rotate, target_v = self._calc_steering_with_navigation(ego)
        target_acc = self._calc_acceleration_idm_lite(observation, ego, front_dist, front_v, target_v)

        # 5. 常规舒适度滤波
        target_acc, target_rotate = self._apply_comfort_filter(target_acc, target_rotate)

        # 6. 【终极兜底】动力学校验防火墙
        return self._apply_physics_limits(target_acc, target_rotate, ego.v)

    def _apply_physics_limits(self, target_acc: float, target_rotate: float, current_v: float) -> list:
        """
        终极动力学强制校验拦截器，逻辑严格对齐 functions.py。
        保证输出的 acc 和 rot 绝对不会被外部判定为非法。
        """
        # 1. 防止刹车过猛导致下一帧速度变负数 (倒车)
        cur_v = current_v + target_acc * self.dt
        if cur_v < 0:
            target_acc = -current_v / self.dt
        else:
            # 2. 限制纵向加加速度 (Jerk) 在物理极限内
            jerk = (target_acc - self.last_acc) / self.dt
            if abs(jerk) > self.SYS_JERK_LIMIT:
                jerk = np.clip(jerk, -self.SYS_JERK_LIMIT, self.SYS_JERK_LIMIT)
                target_acc = self.last_acc + jerk * self.dt

        # 3. 限制方向盘转角变化率 (Rotation Rate)
        rot_rate = (target_rotate - self.last_rotate) / self.dt
        if abs(rot_rate) > self.SYS_ROT_RATE_LIMIT:
            rot_rate = np.clip(rot_rate, -self.SYS_ROT_RATE_LIMIT, self.SYS_ROT_RATE_LIMIT)
            target_rotate = self.last_rotate + rot_rate * self.dt

        # 4. 绝对幅值限幅
        final_acc = np.clip(target_acc, -self.SYS_ACC_LIMIT, self.SYS_ACC_LIMIT)
        final_rotate = np.clip(target_rotate, -self.SYS_ROT_LIMIT, self.SYS_ROT_LIMIT)

        # 全局状态更新 (全代码中仅在此处更新上一步状态，确保状态一致性)
        self.last_acc = float(final_acc)
        self.last_rotate = float(final_rotate)

        return [self.last_acc, self.last_rotate]

    def _apply_comfort_filter(self, target_acc: float, target_rotate: float) -> tuple:
        """舒适度约束（柔和的限制，非强制，不更新自身状态）"""
        max_delta_acc = self.max_jerk * self.dt 
        acc_diff = np.clip(target_acc - self.last_acc, -max_delta_acc, max_delta_acc)
        final_acc = np.clip(self.last_acc + acc_diff, self.dec_limit, self.acc_limit)
        
        rotate_diff = np.clip(target_rotate - self.last_rotate, -self.max_steer_rate * self.dt, self.max_steer_rate * self.dt)
        final_rotate = np.clip(self.last_rotate + rotate_diff, -0.6, 0.6) 

        return float(final_acc), float(final_rotate)

    def _scan_surroundings_obb(self, observation: Observation, ego):
        """使用 OBB 进行精确碰撞扫描"""
        front_dist = float('inf')
        front_v = 0.0
        rear_dist = float('inf')
        rear_v = 0.0
        surrounding_objs = [] 

        lane_margin = ego.width / 2 + 0.5 

        for category in ['vehicle', 'bicycle', 'pedestrian']:
            if category not in observation.object_info: continue
            for obj_name, obj in observation.object_info[category].items():
                length = getattr(obj, 'length', 0.0)
                width = getattr(obj, 'width', 0.0)
                if length == 0: length = 4.0 if category == 'vehicle' else 0.8
                if width == 0: width = 1.8 if category == 'vehicle' else 0.8

                cos_o = math.cos(obj.yaw)
                sin_o = math.sin(obj.yaw)
                hl, hw = length / 2, width / 2
                corners = [(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)]
                
                local_corners = []
                for cx, cy in corners:
                    global_x = obj.x + cx * cos_o - cy * sin_o
                    global_y = obj.y + cx * sin_o + cy * cos_o
                    
                    dx = global_x - ego.x
                    dy = global_y - ego.y
                    local_x = dx * math.cos(-ego.yaw) - dy * math.sin(-ego.yaw)
                    local_y = dx * math.sin(-ego.yaw) + dy * math.cos(-ego.yaw)
                    local_corners.append((local_x, local_y))

                min_x = min(c[0] for c in local_corners)
                max_x = max(c[0] for c in local_corners)
                min_y = min(c[1] for c in local_corners)
                max_y = max(c[1] for c in local_corners)

                surrounding_objs.append((min_x, max_x, min_y, max_y, obj.v))

                if min_y < lane_margin and max_y > -lane_margin:
                    if max_x > 0: 
                        dist = max(0.0, min_x)
                        if dist < front_dist:
                            front_dist = dist
                            front_v = obj.v
                    elif min_x < 0: 
                        dist = max(0.0, abs(max_x))
                        if dist < rear_dist:
                            rear_dist = dist
                            rear_v = obj.v

        return front_dist, front_v, rear_dist, rear_v, surrounding_objs

    def _check_emergency_avoidance(self, ego, front_dist, front_v, rear_dist, rear_v, surrounding_objs):
        """紧急避险决策树：请求最高火力输出"""
        front_rel_v = ego.v - front_v 
        rear_rel_v = rear_v - ego.v   

        ttc_front = front_dist / front_rel_v if front_rel_v > 0.5 else float('inf')
        ttc_rear = rear_dist / rear_rel_v if rear_rel_v > 0.5 else float('inf')

        if ttc_rear < self.emergency_ttc_rear and rear_dist < 20.0:
            if front_dist > (ego.v * 2.0 + 15.0): 
                return [self.phys_max_acc, 0.0, "REAR_ESCAPE_ACCEL"] 
            else:
                safe_lane_idx = self._find_safe_adjacent_lane(ego, surrounding_objs)
                if safe_lane_idx != -1:
                    self.emergency_state = "REAR_ESCAPE_STEER"
                    self.emergency_target_lane = safe_lane_idx
                    rotate = self._force_steer_to_lane(ego, safe_lane_idx)
                    return [self.phys_max_acc, rotate, "REAR_ESCAPE_STEER"]

        if front_dist < (ego.v * self.emergency_ttc_front + 2.0) and ttc_front < self.emergency_ttc_front:
            safe_lane_idx = self._find_safe_adjacent_lane(ego, surrounding_objs)
            if safe_lane_idx != -1:
                self.emergency_state = "FRONT_AES"
                self.emergency_target_lane = safe_lane_idx
                rotate = self._force_steer_to_lane(ego, safe_lane_idx)
                return [self.phys_max_dec * 0.4, rotate, "FRONT_AES_LANE_CHANGE"]
            else:
                self.emergency_state = "FRONT_AEB"
                return [self.phys_max_dec, 0.0, "FRONT_AEB_FULL_BRAKE"]

        if self.emergency_state in ["FRONT_AES", "REAR_ESCAPE_STEER"]:
             target_lane = self.global_lanes[self.emergency_target_lane]
             dx = target_lane[:, 0] - ego.x
             dy = target_lane[:, 1] - ego.y
             dist_to_target_center = np.min(np.hypot(dx, dy))
             
             if dist_to_target_center < 0.6:
                 self.emergency_state = "NORMAL"
                 self.current_lane_idx = self.emergency_target_lane
             else:
                 rotate = self._force_steer_to_lane(ego, self.emergency_target_lane)
                 acc = self.phys_max_dec * 0.4 if self.emergency_state == "FRONT_AES" else self.phys_max_acc
                 return [acc, rotate, f"EXECUTING_{self.emergency_state}"]

        return None 

    def _find_safe_adjacent_lane(self, ego, surrounding_objs):
        if not self.global_lanes or self.current_lane_idx == -1: return -1
        best_safe_lane = -1
        min_lat_dist = float('inf')

        for i, lane_pts in enumerate(self.global_lanes):
            if i == self.current_lane_idx: continue
            
            dx = lane_pts[:, 0] - ego.x
            dy = lane_pts[:, 1] - ego.y
            dist = np.min(np.hypot(dx, dy))
            
            if 2.0 < dist < 5.0:
                is_safe = True
                closest_pt = lane_pts[np.argmin(np.hypot(dx, dy))]
                local_lane_y = (closest_pt[0] - ego.x) * math.sin(-ego.yaw) + (closest_pt[1] - ego.y) * math.cos(-ego.yaw)
                lane_side = np.sign(local_lane_y) 

                for min_x, max_x, min_y, max_y, obj_v in surrounding_objs:
                    if (lane_side > 0 and max_y > 1.5) or (lane_side < 0 and min_y < -1.5):
                        if -15.0 < max_x and min_x < 30.0:
                            is_safe = False
                            break
                
                if is_safe and dist < min_lat_dist:
                    min_lat_dist = dist
                    best_safe_lane = i
                    
        return best_safe_lane

    def _force_steer_to_lane(self, ego, target_lane_idx) -> float:
        target_lane = self.global_lanes[target_lane_idx]
        lookahead_distance = max(6.0, 0.4 * ego.v) 
        
        dx = target_lane[:, 0] - ego.x
        dy = target_lane[:, 1] - ego.y
        target_idx = np.argmin(np.hypot(dx, dy))
        
        while target_idx < len(target_lane):
            dist = math.hypot(target_lane[target_idx, 0] - ego.x, target_lane[target_idx, 1] - ego.y)
            if dist >= lookahead_distance: break
            target_idx += 1

        if target_idx >= len(target_lane): target_idx = len(target_lane) - 1
        target_point = target_lane[target_idx]

        alpha = math.atan2(target_point[1] - ego.y, target_point[0] - ego.x) - ego.yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi

        rotate = math.atan2(2.0 * (self.wheelbase * 0.7) * math.sin(alpha), lookahead_distance)
        # 修正：紧急避险也不能超过系统的绝对极限 0.699
        return float(np.clip(rotate, -self.SYS_ROT_LIMIT, self.SYS_ROT_LIMIT))

    def _calc_steering_with_navigation(self, ego) -> tuple:
        if not self.global_lanes: return 0.0, self.target_speed

        best_lane_idx = -1
        best_point_idx = -1
        min_cost = float('inf')
        need_global_search = True
        
        if self.current_lane_idx != -1:
            current_lane = self.global_lanes[self.current_lane_idx]
            dx = current_lane[:, 0] - ego.x
            dy = current_lane[:, 1] - ego.y
            distances = np.hypot(dx, dy)
            closest_idx = np.argmin(distances)
            
            lane_end_point = current_lane[-1]
            end_dist_to_dest = math.hypot(lane_end_point[0] - self.destination[0], lane_end_point[1] - self.destination[1])
            
            if distances[closest_idx] < 2.0 and end_dist_to_dest < 40.0:
                best_lane_idx = self.current_lane_idx
                best_point_idx = closest_idx
                need_global_search = False

        if need_global_search:
            for i, lane_pts in enumerate(self.global_lanes):
                if len(lane_pts) < 2: continue
                
                dx = lane_pts[:, 0] - ego.x
                dy = lane_pts[:, 1] - ego.y
                distances = np.hypot(dx, dy)
                closest_idx = np.argmin(distances)
                dist = distances[closest_idx]

                if dist > 8.0: continue 

                lane_end_point = lane_pts[-1]
                dist_end_to_dest = math.hypot(lane_end_point[0] - self.destination[0], lane_end_point[1] - self.destination[1])

                idx1 = closest_idx
                idx2 = min(closest_idx + 3, len(lane_pts) - 1)
                if idx1 == idx2: idx1 = max(0, idx2 - 3)
                lane_heading = math.atan2(lane_pts[idx2, 1] - lane_pts[idx1, 1], lane_pts[idx2, 0] - lane_pts[idx1, 0])
                heading_diff = abs((lane_heading - ego.yaw + math.pi) % (2 * math.pi) - math.pi)

                cost = dist + 8.0 * heading_diff + 0.8 * dist_end_to_dest
                if heading_diff > math.pi / 2: cost += 1000.0 

                if cost < min_cost:
                    min_cost = cost
                    best_lane_idx = i
                    best_point_idx = closest_idx
            
            self.current_lane_idx = best_lane_idx

        if best_lane_idx == -1: return 0.0, self.target_speed

        target_lane = self.global_lanes[best_lane_idx]
        dynamic_lookahead = self.lookahead_base + self.lookahead_gain * ego.v
        
        target_idx = best_point_idx
        while target_idx < len(target_lane):
            dist = math.hypot(target_lane[target_idx, 0] - ego.x, target_lane[target_idx, 1] - ego.y)
            if dist >= dynamic_lookahead: break
            target_idx += 1

        if target_idx >= len(target_lane): target_idx = len(target_lane) - 1
        target_point = target_lane[target_idx]

        alpha = math.atan2(target_point[1] - ego.y, target_point[0] - ego.x) - ego.yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi

        rotate = math.atan2(2.0 * self.wheelbase * math.sin(alpha), dynamic_lookahead)
        
        # 修正：保证在返回之前不越过 0.699 系统极限
        rotate = np.clip(rotate, -self.SYS_ROT_LIMIT, self.SYS_ROT_LIMIT)

        # 引入弯道限速逻辑
        if abs(alpha) < 0.08:
            target_v = self.target_speed
        else:
            a_y_max = 3.0  
            abs_sin_alpha = max(abs(math.sin(alpha)), 1e-4) 
            turning_radius = dynamic_lookahead / (2.0 * abs_sin_alpha)
            v_max_curve = math.sqrt(a_y_max * turning_radius)
            target_v = min(self.target_speed, v_max_curve) 

        return float(rotate), float(target_v)

    def _calc_acceleration_idm_lite(self, observation: Observation, ego, front_dist, front_v, target_v) -> float:
        if observation.light_info and "RED" in str(observation.light_info).upper():
            return self.dec_limit 

        free_road_acc = 1.5 * (target_v - ego.v)

        if front_dist < 80.0:
            rel_v = ego.v - front_v  
            dynamic_safe_dist = self.static_safe_dist + self.time_gap * ego.v 

            if front_dist < dynamic_safe_dist:
                if front_dist < 4.0: return self.dec_limit 
                brake_acc = -0.4 * (dynamic_safe_dist - front_dist) - 0.8 * rel_v
                return brake_acc
            else:
                if rel_v > 0: 
                    return 0.6 * (front_v - ego.v) + 0.02 * (front_dist - dynamic_safe_dist)
                else:
                    return free_road_acc
        else:
            return free_road_acc