import socket
import shutil
from sympy import false
import voice2text
import torch
from pathlib import Path
from qwen_asr import Qwen3ASRModel
import TTS
import myTools
import actions
import os
import json
HOST = "2408:8256:2288:a9e2:a19b:8431:2982:b48d" # 服务端 IP（本机测试用 127.0.0.1）
PORT = 8888


def main():
    text=""
    input_mode = 2 # 切换输入模式
    client_socket = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    home_status = actions.HomeStatus() # 初始化状态机
    # ===== 加载 Qwen3-ASR 模型 =====
    print("正在加载 Qwen3-ASR 模型...")
    model_dir = Path("voice2text/Qwen3-ASR-1___7B")
    asr_model = Qwen3ASRModel.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_new_tokens=512,
    )
    user_path = "user_data"
    local_user_list = [p.name for p in Path(user_path).iterdir() if p.is_dir()]
    print("模型加载完成！")
    try:
        """开始运行的时候就先建立连接"""
        client_socket.connect((HOST, PORT))
        print(f"[客户端] 已连接到 {HOST}:{PORT}")
        is_connected = True
        # 登录
        login = false
        while not login:
            if not is_connected:
                # 如果之前有断开过连接就在while循环开始的时候重新建立
                client_socket.connect((HOST, PORT))
                print(f"[客户端] 已连接到 {HOST}:{PORT}")
                is_connected = True
            print("请问是要登录还是注册：（1.登录，2.注册）")
            num = input()
            print("请输入用户名：")
            username = input()
            if username in local_user_list:
                print("本地数据当中有该用户")
            else:
                print("本地数据当中不存在该用户，当前无法从服务器当中获取本地需要存放的数据，请手动添加对应文件后再登录")
                continue
            print("请输入密码：")
            password = input()
            if num == "1":
                client_socket.sendall("login$".encode("utf-8"))
                client_socket.sendall((username + "$").encode("utf-8"))
                client_socket.sendall((password + "$").encode("utf-8"))

                recv_buf = b""
                result, recv_buf = myTools.get_a_message(client_socket, recv_buf)
                if result == "login_success":
                    login = True
                    print("登录成功")
                    try:
                        with open("action_prompt.txt", 'r', encoding='utf-8') as f:
                            action_prompt = f.read().strip()
                            client_socket.sendall((action_prompt+"$").encode("utf-8"))
                    except FileNotFoundError:
                        print("action_prompt.txt文件缺失，请检查客户端")
                        client_socket.close()
                        return
                    recv_buf = b""
                    payload, recv_buf = myTools.get_a_message(client_socket, recv_buf)
                    character_name_list = json.loads(payload)
                    print(f"可选角色：{character_name_list}")
                    print("请选择对话角色：")
                    character_name = input()
                    client_socket.sendall((character_name + "$").encode("utf-8"))
                    character_path = user_path + "/" + username + "/" + character_name

                    segement_cut_limit = 15  # 默认切片限制为 15
                    hello = "你好呀，这里是团宝" # 默认打招呼语音
                    try:
                        with open(character_path+"/segement_cut_limit.txt", 'r', encoding='utf-8') as f:
                            segement_cut_limit = int(f.read().strip())
                        with open(character_path+"/hello.txt", 'r', encoding='utf-8') as f:
                            hello = f.read().strip()
                            print(hello)
                    except FileNotFoundError:
                        print("本地文件缺失，使用默认切片上限和hello语音")
                    segments = myTools.split_by_chinese(hello, limit=segement_cut_limit)
                    TTS.segments2voice(character_name, character_path, segments, "surprise", 70)
                    recv_buf = b""
                    memory_management_is_success, recv_buf = myTools.get_a_message(client_socket, recv_buf)
                    if memory_management_is_success == "memory_management_unsuccess":
                        print("记忆管理失败，服务器端的是否请求和聊天记录的条数对不上")
                        # 服务器那边已经关闭了连接，这里直接return就可以了,return之后也会执行最外层的finally来关闭连接
                        return
                    """**********************************************************************************************************"""
                    """从这里开始是登录成功之后可以执行的所有逻辑，都写入一个大的while循环"""
                    """整个部分的主要逻辑如下"""
                    """1.先判断用户要做什么操作（req）"""
                    """2.根据该操作向用户获取所需的信息，有一些发给服务器，有一些保存到客户端本地"""
                    """3.接收服务器反馈并做相应处理"""
                    """4.如果是连接断开就直接关闭客户端"""
                    try:
                        while True:
                            print("请输入需要向服务器发送的请求：（1.chat 2.change_character 3.back2login [输入quit退出]）添加和删除角色需要手动到后台添加")
                            req = input()
                            if req == "1":
                                if input_mode == 1:
                                    text = input("请输入: ")  # 读取键盘输入
                                    if text == "":
                                        print("text为空")
                                        continue
                                elif input_mode == 2:
                                    print("正在倾听......")
                                    text = voice2text.v2t(asr_model)
                                print(f"输入：{text}")
                                # 发送文本，必须以 $ 结尾
                                client_socket.sendall("chat$".encode("utf-8"))
                                client_socket.sendall((text + "$").encode("utf-8"))
                                client_socket.sendall((home_status.to_prompt() + "$").encode("utf-8"))
                                # recv_buf必须定义在外层，不然会丢失信息
                                recv_buf = b""
                                reply, recv_buf = myTools.get_a_message(client_socket, recv_buf)
                                control_code_str, recv_buf = myTools.get_a_message(client_socket, recv_buf)
                                # 0: "sadness", 1: "happiness", 2: "like", 3: "anger", 4: "fear", 5: "surprise", 6: "disgust"
                                sentiment_label, recv_buf = myTools.get_a_message(client_socket, recv_buf)  # 接收情感标签
                                sentiment_confidence, recv_buf = myTools.get_a_message(client_socket,recv_buf)  # 接收情感标签可信度（这是一个浮点数，需要做类型转换）
                                print(f"{character_name}：{reply}")
                                print(f"控制代码：{control_code_str}")
                                print(f"情感标签：{sentiment_label}")
                                print(f"情感可信度{sentiment_confidence}")
                                if control_code_str != "":
                                    for ch in control_code_str:
                                        code = int(ch)
                                        actions.do_action(home_status, code)
                                    print(home_status.to_prompt())
                                # ---------- 调用语音生成 ----------
                                # segments = myTools.split_by_chinese(reply, limit=segement_cut_limit)
                                segments = [reply]
                                TTS.segments2voice(character_name, character_path, segments, sentiment_label, 90)
                            elif req == "2":
                                print("请输入需要切换的角色名称：")
                                change_name = input()
                                if change_name == character_name:
                                    print("无法切换为当前角色")
                                    continue
                                client_socket.sendall("change_character$".encode("utf-8"))
                                client_socket.sendall((change_name + "$").encode("utf-8"))
                                recv_buf = b""
                                result, recv_buf = myTools.get_a_message(client_socket, recv_buf)
                                if result == "change_success":
                                    print("角色切换成功")
                                    # 在这里写客户端的处理
                                    character_name =change_name
                                elif result == "change_unsuccess":
                                    print("角色切换失败")
                            elif req == "3":
                                print("返回登录")
                                client_socket.sendall("back2login$".encode("utf-8"))
                                recv_buf = b""
                                result, recv_buf = myTools.get_a_message(client_socket, recv_buf)
                                if result == "back_success":
                                    login = False
                                    break
                            elif req == "quit":
                                print("退出")
                                recv_buf = b""
                                quit_success, recv_buf = myTools.get_a_message(client_socket, recv_buf)
                                if quit_success == "quit_success":
                                    print("退出成功")
                                    break
                    except Exception as e:
                        # 主要是用来处理短线异常，此时还未成功登录，所以不用担心数据保存，和下面不同
                        print(f"未知异常: {type(e).__name__}: {e}")
                        client_socket.close()
                        return
                elif result == "password_uncorrected":
                    print("密码错误")
                elif result == "user_not_exists":
                    print("用户名不存在")
                elif result == "character_not_exist":
                    print("登录时所请求的角色不存在")
                # 这个是由服务器抛出的自定义异常返回的字符串，所以不管是注册还是登录都需要处理
                elif result == "ClientDisconnected":
                    print("连接意外断开")
            elif num == "2":
                client_socket.sendall("setup$".encode("utf-8"))
                client_socket.sendall((username + "$").encode("utf-8"))
                client_socket.sendall((password + "$").encode("utf-8"))
                recv_buf = b""
                result, recv_buf = myTools.get_a_message(client_socket, recv_buf)
                if result == "setup_success":
                    # 将 new_user复制到user_data文件夹下面并修改名称为username
                    src_dir = os.path.join("new_user")
                    dst_dir = os.path.join("user_data", username)
                    try:
                        # 复制整个目录
                        shutil.copytree(src_dir, dst_dir)
                        print(f"账号 {username} 创建成功")
                        continue
                    except FileNotFoundError as e:
                        print(f"创建账号失败: 源目录 new_user 不存在 -> {e}")
                        continue
                    except Exception as e:
                        print(f"创建账号失败: {e}")
                        continue
                    print("账号创建成功")
                elif result == "username_exist":
                    print("用户已存在，请登录")
                elif result == "new_user_not_exist":
                    print("new_user文件夹不存在")
                elif result == "setup_unsuccess":
                    print("创建账号失败")
                # 这个是由服务器抛出的自定义异常返回的字符串，所以不管是注册还是登录都需要处理
                elif result == "ClientDisconnected":
                    print("连接意外断开")
    except Exception as e:
        # 主要是用来处理短线异常，此时还未成功登录，所以不用担心数据保存，和下面不同
        print(f"未知异常: {type(e).__name__}: {e}")
    finally:
        client_socket.close()
        print("[客户端] 已关闭")


if __name__ == "__main__":
    main()