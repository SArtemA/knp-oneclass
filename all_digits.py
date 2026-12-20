import csv
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import OneClassSVM
import oneclass_snn as knp
from compare_digits import make_model


def parallel(model, x, backend):
    batches = np.array_split(x, min(4,len(x)))
    with ThreadPoolExecutor(max_workers=4) as pool:
        return np.concatenate(list(pool.map(lambda a: model.decision_function(a, backend), batches)))




def partition(y, d):
    order = np.random.default_rng(42).permutation(np.flatnonzero(y == d))
    train = order[:len(order)*7//10]
    rest = np.setdiff1d(np.arange(len(y)),train)
    val, test = train_test_split(rest,train_size=.33,stratify=y[rest],random_state=123)
    return train, val, test


def save_csv(path, rows):
    tmp = path.with_suffix('.part')
    with tmp.open('w',newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def evaluate(d,x,y,tr,te,out):
    normal = y[te] == d
    rows = []
    data = dict(index=te,label=y[te],train=tr)
    for name in ('4000','7000','SVM'):
        diff = cpu_s = alt_s = ''
        threshold = 0.
        if name == 'SVM':
            model = OneClassSVM(nu=.1,kernel='rbf',gamma='scale').fit(x[tr])
            scores = model.decision_function(x[te])
            pred = model.predict(x[te]) == 1
        else:
            model = make_model(name=='7000')
            if model.activation_threshold != int(name):
                raise ValueError('model settings changed')
            model.fit(x[tr])
            threshold = model.threshold_
            start = time.monotonic()
            cpu = parallel(model,x[te],knp.BACKEND_CPU)
            cpu_s = time.monotonic()-start
            start = time.monotonic()
            scores = parallel(model,x[te],knp.BACKEND_ALTAI)
            alt_s = time.monotonic()-start
            if cpu.shape != normal.shape or scores.shape != normal.shape:
                raise ValueError('score count mismatch')
            diff = int(np.count_nonzero(cpu != scores))
            data['cpu'+name] = cpu
            pred = scores >= threshold
        data['score'+name] = scores
        data['normal'+name] = pred
        rows.append(dict(digit=d,model=name,train=len(tr),n=len(te),normal=int(normal.sum()),
                         threshold=threshold,auc=roc_auc_score(normal,scores),
                         ba=balanced_accuracy_score(normal,pred),accuracy=np.mean(pred==normal),
                         fp=int(np.sum(normal & ~pred)),fn=int(np.sum(~normal & pred)),
                         diff=diff,cpu_s=cpu_s,alt_s=alt_s))
        print('done',rows[-1],flush=True)
        save_csv(out/f'class-{d}.csv',rows)
    np.savez_compressed(out/f'scores-{d}.npz',**data)
    return rows


def worker(d):
    x,y = load_digits(return_X_y=True)
    tr,_,te = partition(y,d)
    return evaluate(d,x,y,tr,te,Path('/out'))


def report(rows,out):
    models = ('4000','7000','SVM')
    lookup = {(r['digit'],r['model']):r for r in rows}
    if len(rows)!=30 or set(lookup)!={(d,m) for d in range(10) for m in models}:
        raise ValueError('Incomplete comparison')
    save_csv(out/'summary.csv',rows)
    lines = ['# Digits: проверка порога на десяти цифрах', '',
             'Каждая цифра по очереди считается нормой, остальные — аномалиями. Веса обучены на 70% примеров нормы (seed 42). Из остатка выделено 33% на валидацию со стратификацией (seed 123); только оставшиеся примеры идут в контроль. Порог 7000 ранее подобран для нуля. Для других цифр подбора нет. Изображения повторяются между задачами, поэтому это не десять независимых выборок.', '',
             'SNN: 6 прототипов, 30 шагов. Порог решения — 10-й процентиль тренировочного отклика CPU. Ниже — результаты AltAI-2. SVM: RBF, nu=0.1, gamma=scale. ROC AUC измеряется по норме. BA — среднее долей верно принятых нормальных и обнаруженных аномальных изображений.', '',
             '|Модель|Средняя BA|Средняя accuracy|Средняя ROC AUC|Ложные тревоги|Пропуски|', '|---|---:|---:|---:|---:|---:|']
    for m in models:
        group=[lookup[d,m] for d in range(10)]
        ba,acc,auc=[np.mean([r[k] for r in group]) for k in ('ba','accuracy','auc')]
        lines.append(f"|{m}|{ba:.2%}|{acc:.2%}|{auc:.4f}|{sum(r['fp'] for r in group)}|{sum(r['fn'] for r in group)}|")
    lines += ['', 'Средние невзвешенные, ошибки суммированы по задачам.', '',
              '|Норма|Тест|BA 4000|BA 7000|BA SVM|Порог решения 7000|Ложные тревоги / пропуски 7000|','|---|---:|---:|---:|---:|---:|---:|']
    for d in range(10):
        a,b,c=[lookup[d,m] for m in models]
        lines.append(f"|{d}|{b['n']}|{a['ba']:.2%}|{b['ba']:.2%}|{c['ba']:.2%}|{b['threshold']:.2f}|{b['fp']} / {b['fn']}|")
    snn=[r for r in rows if r['model']!='SVM']
    diff=sum(r['diff'] for r in snn)
    zero=[r['digit'] for r in snn if r['model']=='7000' and r['threshold']==0]
    wins=sum(lookup[d,'7000']['ba']>lookup[d,'4000']['ba'] for d in range(10))
    lines += ['',f'При 7000 сбалансированная точность выше, чем при 4000, в {wins} задачах из 10.',
              f"Расхождений CPU и AltAI-2: {diff} из {sum(r['n'] for r in snn)} оценок.",
              f"Нулевой порог решения при 7000: {zero or 'нет'}. При нулевом пороге любой неотрицательный отклик считается нормой: детектор не выдаёт тревог.", '',
              '## Выводы по коду',
              '- Следующая проверка: калибровать порог активации на тренировочных данных по распределению откликов, отдельно отслеживать нулевой порог и долю одинаковых оценок. Не выбирать параметры по контрольным данным.',
              '- C++ создаёт сеть и загружает бэкенд для каждого изображения. Перед повторным использованием исполнителя проверить сброс состояния на перестановках входов. Проверять длины строк в самом C++ до обращения к весам.',
              '- В этом прогоне входы разделены на четыре части с независимыми временными каталогами; порядок сохранён. Время в CSV включает запуск, сериализацию и инференс, но не обучение. Это не производительность физического чипа.',
              '- Для воспроизводимости закрепить базовый образ по идентификатору, включить сборку C++ в Dockerfile и заменить принудительное удаление knp_warmup в deploy_knp.sh уникальным именем.', '',
              'Полные метрики: [summary.csv](summary.csv). scores-N.npz содержит индексы, метки, оценки обоих бэкендов и решения.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines[:26]),flush=True)
    if diff: raise RuntimeError('Backend mismatch')


if __name__ == '__main__':
    rows=[]
    for digit in range(10):
        rows.extend(worker(digit))
    report(rows,Path('/out'))
