import math 
def compute_monitoring_metrics(system_type: str, y_true: list, y_pred: list) -> dict:
    """
    Returns a dictionary of metrics.
    """
    # Write code here
    n = len(y_true)
    if system_type=="classification":
        tp = sum(1 for t,p in zip(y_true, y_pred) if t==1 and p==1)
        tn = sum(1 for t,p in zip(y_true, y_pred) if t==0 and p==0)
        fp = sum(1 for t,p in zip(y_true, y_pred) if t==0 and p==1)
        fn = sum(1 for t,p in zip(y_true, y_pred) if t==1 and p==0)
        accuracy = (tp+tn)/n
        precision = tp / (tp+fp) if (tp+fp) else 0.0
        recall = tp / (tp+fn) if (tp+fn) else 0.0
        f1 = 2 * precision * recall / (precision+recall) if (precision+recall) else 0.0
        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1)
        }

    if system_type=="regression":
        errors = [t-p for t, p in zip(y_true,y_pred)]
        mae = sum(abs(e) for e in errors) / n 
        rmse = math.sqrt(sum(e*e for e in errors)/n)
        return {"mae":float(mae), "rmse": float(rmse)}
    if system_type=="ranking":
        order = sorted(range(n), key=lambda i: -y_pred[i] )
        top3 = order[:3]
        hits = sum(1 for i in top3 if y_true[i]==1)
        total_relevant = sum(1 for t in y_true if t==1)
        precisions_at_3 = hits/3
        recall_at_3 = hits/ total_relevant if total_relevant else 0.0
        return {
            "precision_at_3": float(precisions_at_3),
            "recall_at_3" : float(recall_at_3)
        }

    raise ValueError(f"Unknown system_type:{system_type}")
        
        
        