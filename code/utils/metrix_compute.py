def evaluate_metrics(preds, labels):
    preds = preds.view(-1).byte()
    labels = labels.view(-1).byte()
    TP = (preds & labels).sum().item()
    FP = (preds & (~labels)).sum().item()
    FN = ((~preds) & labels).sum().item()

    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    iou = TP / (TP + FP + FN + 1e-8)
    return iou, f1, recall, precision
