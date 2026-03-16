#!/usr/bin/env python3
"""SVD — compute singular values via eigenvalues of A^T A."""
import math

def mat_mul(A, B):
    m,n,p = len(A),len(B),len(B[0])
    return [[sum(A[i][k]*B[k][j] for k in range(n)) for j in range(p)] for i in range(m)]

def transpose(A):
    m,n = len(A),len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]

def singular_values(A, num_iter=100):
    AtA = mat_mul(transpose(A), A); n = len(AtA)
    values = []
    M = [row[:] for row in AtA]
    for _ in range(n):
        # Power iteration on M
        b = [1.0]*n
        for _ in range(num_iter):
            Ab = [sum(M[i][j]*b[j] for j in range(n)) for i in range(n)]
            norm = math.sqrt(sum(x*x for x in Ab))
            if norm < 1e-15: break
            b = [x/norm for x in Ab]
        ev = sum(sum(M[i][j]*b[j] for j in range(n))*b[i] for i in range(n))
        values.append(math.sqrt(max(0, ev)))
        # Deflate
        for i in range(n):
            for j in range(n): M[i][j] -= ev * b[i] * b[j]
    return sorted(values, reverse=True)

def main():
    A = [[3,2,2],[2,3,-2]]
    sv = singular_values(A)
    print(f"Singular values: {[f'{s:.4f}' for s in sv]}")

if __name__ == "__main__": main()
