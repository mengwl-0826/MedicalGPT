# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Train a model from SFT using PPO
"""

import os
import torch
from torch.utils.data import DataLoader
from dataclasses import dataclass, field
from glob import glob
from typing import Optional
from datasets import load_dataset
from loguru import logger
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    HfArgumentParser,
    AutoModelForCausalLM,
)
from trl import (
    PPOTrainer,
    ModelConfig,
    get_peft_config,
    AutoModelForCausalLMWithValueHead  # 统一导入，避免局部导入
)

from trl import PPOConfig as BasePPOConfig

@dataclass
class PPOConfig(BasePPOConfig):
    # 新增混合精度配置字段
    fp16: bool = field(default=False, metadata={"help": "Whether to use fp16 mixed precision training."})
    bf16: bool = field(default=False, metadata={"help": "Whether to use bf16 mixed precision training."})


from template import get_conv_template

# 环境变量配置：禁用并行分词器和解决KMP冲突
os.environ["TOKENIZERS_PARALLELISM"] = "FALSE"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import os
# 强制禁用 CUDA，避免任何代码尝试使用 GPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TORCH_DEVICE"] = "cpu"

@dataclass
class PPOArguments:
    """
    The name of the Casual LM model we wish to fine with PPO
    """
    dataset_name: Optional[str] = field(default=None, metadata={"help": "Dataset name."})
    dataset_config: Optional[str] = field(default=None, metadata={"help": "Dataset configuration name."})
    dataset_train_split: str = field(default="train", metadata={"help": "Dataset split to use for training."})
    dataset_test_split: str = field(default="test", metadata={"help": "Dataset split to use for evaluation."})
    train_file_dir: Optional[str] = field(default=None, metadata={"help": "The input jsonl data file folder."})
    validation_file_dir: Optional[str] = field(default=None, metadata={"help": "The evaluation jsonl file folder."}, )
    template_name: Optional[str] = field(default="vicuna", metadata={"help": "The template name."})
    max_source_length: Optional[int] = field(default=1024, metadata={"help": "Max length of prompt input text"})

    reward_model_name_or_path: Optional[str] = field(default=None, metadata={"help": "Path to the reward model."})
    
    lora_rank: int = field(default=8, metadata={"help": "Rank of LoRA matrices."})

    do_train: bool = field(default=False, metadata={"help": "Whether to run training."})
    max_steps: int = field(default=1000, metadata={"help": "Total number of training steps to perform."})
    save_steps: int = field(default=500, metadata={"help": "Save checkpoint every X steps."})
    output_dir: str = field(default="./outputs", metadata={"help": "Directory to save model outputs."})

    reward_baseline: float = field(default=0.0, metadata={"help": "Baseline value for reward normalization."})

    device_map: Optional[str] = field(default="cpu", metadata={"help": "Device map for model placement."})  # 固定为CPU

    max_train_samples: Optional[int] = field(default=None, metadata={"help": "Maximum number of training samples to use."})
    max_target_length: int = field(default=256, metadata={"help": "Max length of generated target text."})

    dataset_num_proc: int = field(default=4, metadata={"help": "Number of processes for dataset loading."})


def main():
    parser = HfArgumentParser((PPOArguments, PPOConfig, ModelConfig))
    args, training_args, model_args = parser.parse_args_into_dataclasses()

    # 分布式训练初始化（CPU环境下仅标记主进程）
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main_process = local_rank == 0

    # 仅主进程打印日志
    if is_main_process:
        logger.info(f"Parse args: {args}")
        logger.info(f"Training args: {training_args}")
        logger.info(f"Model args: {model_args}")

    # -------------------------- 1. 加载Tokenizer（无CUDA依赖） --------------------------
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, 
        trust_remote_code=model_args.trust_remote_code
    )
    # 补充特殊token（确保pad/eos/bos存在，避免生成时警告）
    if tokenizer.eos_token_id is None:
        tokenizer.eos_token = tokenizer.sep_token if tokenizer.sep_token is not None else "<|endoftext|>"
        tokenizer.add_special_tokens({"eos_token": tokenizer.eos_token})
        logger.info(f"Add eos_token: {tokenizer.eos_token}, eos_token_id: {tokenizer.eos_token_id}")
    if tokenizer.bos_token_id is None:
        tokenizer.bos_token = tokenizer.eos_token
        tokenizer.add_special_tokens({"bos_token": tokenizer.bos_token})
        tokenizer.bos_token_id = tokenizer.eos_token_id
        logger.info(f"Add bos_token: {tokenizer.bos_token}, bos_token_id: {tokenizer.bos_token_id}")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.unk_token if tokenizer.unk_token is not None else tokenizer.eos_token
        tokenizer.add_special_tokens({"pad_token": tokenizer.pad_token})
        logger.info(f"Add pad_token: {tokenizer.pad_token}, pad_token_id: {tokenizer.pad_token_id}")
    logger.debug(f"Tokenizer: {tokenizer}")

    # -------------------------- 2. 加载模型（全部强制CPU，禁用CUDA） --------------------------
    # 奖励模型（CPU）
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        args.reward_model_name_or_path, 
        trust_remote_code=model_args.trust_remote_code, 
        num_labels=1, 
        device_map="cpu",  # 明确指定CPU
        torch_dtype=torch.float32  # CPU环境推荐float32，避免精度兼容问题
    )
    # 策略模型（带价值头，CPU）
    # 在因果语言模型（CausalLM）的基础上附加一个价值头（Value Head），用于估计状态的价值（Value）
    policy = AutoModelForCausalLMWithValueHead.from_pretrained(
        model_args.model_name_or_path, 
        trust_remote_code=model_args.trust_remote_code,
        device_map="cpu",  # 明确指定CPU
        torch_dtype=torch.float32  # 禁用float16/bfloat16，避免CPU不支持
    )

    # 参考模型（根据PEFT配置加载，同样CPU）
    peft_config = get_peft_config(model_args)
    if peft_config is None:
        ref_policy = AutoModelForCausalLM.from_pretrained(
            model_args.model_name_or_path, 
            trust_remote_code=model_args.trust_remote_code,
            device_map="cpu",
            torch_dtype=torch.float32
        )
    else:
        ref_policy = None

    # -------------------------- 3. 加载并预处理数据集（无CUDA依赖） --------------------------
    prompt_template = get_conv_template(args.template_name)
    # 加载数据集（支持Hub数据集或本地JSON/JSONL）
    if args.dataset_name is not None:
        dataset = load_dataset(
            args.dataset_name,
            args.dataset_config,
            split=args.dataset_train_split
        )
        eval_samples = 100
        train_dataset = dataset.select(range(len(dataset) - eval_samples))
        eval_dataset = dataset.select(range(len(dataset) - eval_samples, len(dataset)))
    else:
        data_files = {}
        # 加载训练数据
        if args.train_file_dir and os.path.exists(args.train_file_dir):
            train_data_files = glob(f'{args.train_file_dir}/**/*.json', recursive=True) + glob(
                f'{args.train_file_dir}/**/*.jsonl', recursive=True)
            logger.info(f"Train files: {', '.join(train_data_files)}")
            data_files["train"] = train_data_files
        # 加载验证数据
        if args.validation_file_dir and os.path.exists(args.validation_file_dir):
            eval_data_files = glob(f'{args.validation_file_dir}/**/*.json', recursive=True) + glob(
                f'{args.validation_file_dir}/**/*.jsonl', recursive=True)
            logger.info(f"Eval files: {', '.join(eval_data_files)}")
            data_files["validation"] = eval_data_files
        dataset = load_dataset('json', data_files=data_files)
        train_dataset = dataset["train"]
        eval_dataset = dataset["validation"].select(range(min(100, len(dataset["validation"]))))
    logger.info(f"Dataset loaded: Train={len(train_dataset)} samples, Eval={len(eval_dataset)} samples")

    # -------------------------- 4. 定义数据处理函数（无CUDA依赖） --------------------------
    def collate_fn(batch, tokenizer):
        """自定义拼接函数：处理变长样本，统一padding到max_length"""
        # 提取input_ids（批次内为列表，每个元素是单样本的input_ids）
        input_ids = [item["input_ids"] for item in batch]
        # 对input_ids进行padding（删除 truncation 参数）
        padded_inputs = tokenizer.pad(
            {"input_ids": input_ids},
            padding="max_length",
            max_length=args.max_source_length,
            # truncation=True,  # 这行导致错误，删除！
            return_tensors="pt"
        )
        # 构造拼接后的批次
        collated_batch = {
            "input_ids": padded_inputs["input_ids"],
            "attention_mask": padded_inputs["attention_mask"]
        }
        return collated_batch


    def compute_rewards(response_ids, tokenizer, reward_model):
        """计算奖励：输入response_ids，输出与批次大小匹配的奖励张量（CPU）"""
        # 1. 解码response_ids为文本
        responses_text = tokenizer.batch_decode(response_ids, skip_special_tokens=True)
        # 2. 奖励模型输入tokenize（CPU）
        rm_inputs = tokenizer(
            responses_text,
            padding="max_length",
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        # 3. 计算奖励（禁用梯度，CPU推理）
        with torch.no_grad():
            rewards = reward_model(**rm_inputs).logits.squeeze(-1)
            rewards = torch.sigmoid(rewards)  # 归一化到0-1区间
        return rewards

    def preprocess_function(examples):
        """预处理函数：将对话数据转换为模型输入格式（input_ids）"""
        new_examples = {"input_ids": []}
        roles = ["human", "gpt"]
        system_prompts = examples.get("system_prompt", [""] * len(examples['conversations']))

        for conv, sys_prompt in zip(examples['conversations'], system_prompts):
            if len(conv) < 2:
                continue
            # 过滤非人类开头的对话
            first_role = conv[0].get("from", "")
            if first_role != roles[0]:
                conv = conv[1:]
            if len(conv) < 2:
                continue
            # 提取交替的人类-模型对话
            messages = []
            for idx, turn in enumerate(conv):
                turn_role = turn.get("from", "")
                if turn_role not in roles:
                    logger.warning(f"Unknown role: {turn_role}, skipped")
                    break
                if turn_role == roles[idx % 2]:
                    messages.append(turn["value"])
            if len(messages) < 2 or len(messages) % 2 != 0:
                continue
            # 按模板构造对话prompt
            # history 是按 “人类提问 - 模型回答” 分组的列表，例如 messages = [q1, a1, q2, a2] 会转换为 [[q1, a1], [q2, a2]]。
            # 通过 prompt_template.get_dialog 按模板格式化对话（如添加角色标记，如 <human>q1</human><gpt>a1</gpt>），并结合系统提示生成最终输入文本
            history = [[messages[k], messages[k+1]] for k in range(0, len(messages), 2)]
            dialog = prompt_template.get_dialog(history, system_prompt=sys_prompt)
            # 对每个prompt进行tokenize
            for i in range(len(dialog) // 2):
                prompt = dialog[2 * i]
                tokenized = tokenizer(prompt, padding=False, truncation=True, max_length=args.max_source_length)
                new_examples["input_ids"].append(tokenized["input_ids"])
        
        return new_examples

    # -------------------------- 5. 预处理数据集（仅主进程执行，避免重复） --------------------------
    if is_main_process:
        # 预处理训练集
        logger.debug(f"Train dataset example before preprocess: {train_dataset[0]}")
        tokenized_train = train_dataset.map(
            preprocess_function,
            batched=True,
            num_proc=args.dataset_num_proc,
            remove_columns=train_dataset.column_names,
            load_from_cache_file=False,
            desc="Preprocessing train dataset"
        )
        # 过滤空样本
        train_dataset = tokenized_train.filter(lambda x: len(x["input_ids"]) > 0)
        # 限制训练样本数量（可选）
        if args.max_train_samples:
            train_dataset = train_dataset.select(range(min(args.max_train_samples, len(train_dataset))))
        logger.info(f"Train dataset after preprocess: {len(train_dataset)} samples")

        # 预处理验证集（仅用于日志，PPO训练暂不使用）
        tokenized_eval = eval_dataset.map(
            preprocess_function,
            batched=True,
            num_proc=args.dataset_num_proc,
            remove_columns=eval_dataset.column_names,
            load_from_cache_file=False,
            desc="Preprocessing eval dataset"
        )
        eval_dataset = tokenized_eval.filter(lambda x: len(x["input_ids"]) > 0)
        logger.info(f"Eval dataset after preprocess: {len(eval_dataset)} samples")

    # -------------------------- 6. 初始化PPOTrainer（CPU配置） --------------------------
    trainer = PPOTrainer(
        config=training_args,
        model=policy,
        ref_model=ref_policy,
        tokenizer=tokenizer,
        dataset=train_dataset if is_main_process else None,  # 仅主进程传入数据集
        data_collator=lambda x: collate_fn(x, tokenizer),  # 自定义拼接函数
    )
    trainer.current_device = torch.device("cpu")

    # -------------------------- 7. PPO训练循环（CPU环境适配） --------------------------
    if args.do_train and is_main_process:
        logger.info("*** Start PPO Training (CPU Mode) ***")
        # 创建数据加载器迭代器
        dataloader_iter = iter(trainer.dataloader)

        for step in range(args.max_steps):
            try:
                # 1. 获取批次数据（CPU张量）
                batch = next(dataloader_iter)
            except StopIteration:
                # 数据集遍历完毕，重新创建迭代器（支持多轮训练）
                dataloader_iter = iter(trainer.dataloader)
                batch = next(dataloader_iter)

            # 2. 生成模型回复（CPU上用原生generate，支持批次）
            responses = policy.generate(
                batch["input_ids"],
                max_new_tokens=args.max_target_length,
                pad_token_id=tokenizer.pad_token_id,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                num_return_sequences=1
            )
            batch["response_ids"] = responses

            # 3. 计算奖励（CPU推理）
            rewards = compute_rewards(batch["response_ids"], tokenizer, reward_model)
            batch["rewards"] = rewards

            # 4. 格式转换：批次张量→单样本列表（满足PPOTrainer.step要求）
            # queries: 输入提示列表，每个元素是(seq_len,)的CPU张量
            queries = [input_ids for input_ids in batch["input_ids"]]
            # responses: 回复列表，每个元素是(seq_len,)的CPU张量
            responses_list = [resp for resp in batch["response_ids"]]
            # rewards: 奖励列表，每个元素是(1,)的CPU张量
            rewards_list = [rew.unsqueeze(0) for rew in batch["rewards"]]

            # 5. 执行PPO单步训练（CPU更新参数）
            stats = trainer.step(queries, responses_list, rewards_list)  # 仅调用1次，删除重复

            # 6. 日志记录（每10步打印一次）
            trainer.log_stats(stats, batch, rewards)
            if (step + 1) % 10 == 0:
                # 计算奖励均值（列表转张量后计算）
                reward_mean = torch.tensor([r.item() for r in rewards_list]).mean().item()
                kl_mean = stats.get("kl", torch.tensor(0.0)).mean().item() if "kl" in stats else 0.0
                logger.info(
                    f"Step {step+1}/{args.max_steps} | "
                    f"Mean Reward: {reward_mean:.2f} | "
                    f"Mean KL: {kl_mean:.4f} | "
                    f"Policy Loss: {stats.get('policy_loss', 0.0):.4f}"
                )

            # 7. 模型保存（按间隔保存）
            if is_main_process:
                trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
