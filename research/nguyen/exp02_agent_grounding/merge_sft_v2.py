from unsloth import FastLanguageModel
model, processor = FastLanguageModel.from_pretrained("runs/sft_v2/lora", max_seq_length=16384, load_in_4bit=False)
model.save_pretrained_merged("runs/sft_v2/merged_16bit", processor, save_method="merged_16bit")
print("[done] merged -> runs/sft_v2/merged_16bit")
