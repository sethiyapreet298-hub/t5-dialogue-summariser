from fastapi import FastAPI,Request
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration ,AutoTokenizer
import torch 
import re
from fastapi.templating import Jinja2Templates 
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

#initialsize our app
app=FastAPI(title="text summariser app",description="text summarisation using t5",version="1.0")

#load model and tokeniser
#load
model_path = "preetsethiya/t5-dialogue-summarizer"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = T5ForConditionalGeneration.from_pretrained(model_path)

#device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device=torch.device("cpu")

print("device: ",device)
model.to(device)

#templating
templates=Jinja2Templates(directory=".")

#input schema
class DialogueInput(BaseModel):
    dialogue: str

def clean_data(text):
    text=re.sub(r"\s+"," ",text)
    text=re.sub(r"\r\n"," ",text)
    text=re.sub(r"<.*?>"," ",text)
    text=text.strip().lower()
    return text


def summarize_dialogue(dialogue:str,model,tokenizer)->str:
    dialogue=clean_data(dialogue)

    inputs=tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    )
    inputs=inputs.to(device)
    model.to(device)
    targets=model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=150,
        num_beams=4,
        early_stopping=True

    )
    summary=tokenizer.decode(targets[0],skip_special_tokens=True)

    return summary

#api endpoints
@app.post("/items/")
async def summarize(dialogue_input:DialogueInput):
    summary=summarize_dialogue(dialogue_input.dialogue,model,tokenizer)
    return {"summary":summary}

@app.get("/",response_class=HTMLResponse)
async def home(request:Request):
    return templates.TemplateResponse(request=request, name="index.html")










