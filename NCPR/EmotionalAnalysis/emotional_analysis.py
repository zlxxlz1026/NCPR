import os

from aip import AipNlp
from EmotionalAnalysis.translate import translate

class EmotionalAnalysis():
    def __init__(self):
        names = ("BAIDU_NLP_APP_ID", "BAIDU_NLP_API_KEY", "BAIDU_NLP_SECRET_KEY")
        missing = [name for name in names if not os.getenv(name, "").strip()]
        if missing:
            raise RuntimeError("Missing Baidu NLP environment variables: " + ", ".join(missing))
        self.client = AipNlp(*(os.environ[name].strip() for name in names))

    def get_score(self, content):
        return self.client.sentimentClassify(content)

if __name__ == '__main__':
    model = EmotionalAnalysis()
    res = model.get_score(translate('yes'))
    print(res)





