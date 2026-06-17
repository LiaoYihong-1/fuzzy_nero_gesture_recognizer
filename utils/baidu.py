import base64
import urllib.parse

# 1. 读取图像文件并转换为 Base64
with open("image.png", "rb") as image_file:
    base64_data = base64.b64encode(image_file.read())
    base64_string = base64_data.decode('utf-8')

# 2. 进行 URL Encode
url_encoded_data = urllib.parse.quote(base64_string)

print(url_encoded_data)