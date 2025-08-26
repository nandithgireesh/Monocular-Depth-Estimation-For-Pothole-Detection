# # import torch
# # torch.cuda.empty_cache()  # ✅ Frees unused GPU memory
# # import torch
# # print(f"Available GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
# import torch
# print("CUDA Available:", torch.cuda.is_available())
# print("CUDA Device Count:", torch.cuda.device_count())
# print("Current Device:", torch.cuda.current_device() if torch.cuda.is_available() else "None")
# print("Device Name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")
import torch
torch.cuda.empty_cache()  # Free up GPU memory
torch.cuda.reset_max_memory_allocated()  # Reset memory tracking

print(f"Allocated GPU Memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print(f"Max Allocated Memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
