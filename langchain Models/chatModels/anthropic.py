from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

# Find current model IDs in Anthropic's model overview:
# https://docs.anthropic.com/en/docs/about-claude/models
model = ChatAnthropic(model='claude-sonnet-5-6')

result = model.invoke('What is the capital of India')

print(result.content)