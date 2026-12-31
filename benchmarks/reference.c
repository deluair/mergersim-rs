#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
typedef struct {
    size_t n,r;
    const double *mass,*mu,*q,*initial;
} Market;
static void residual(size_t n, const double *restrict a, const double *restrict margin,
                     const double *restrict q, double *restrict out) {
    for (size_t i=0;i<n;i++) {
        double v=0;
        for (size_t j=0;j<n;j++) v+=a[i*n+j]*margin[j];
        out[i]=q[i]+v;
    }
}
static void integrate(const Market *m, const double *restrict base, double *restrict shares) {
    size_t n=m->n;
    memset(shares,0,n*sizeof(double));
    for (size_t i=0;i<m->r;i++) {
        const double *row=m->mu+i*n;
        double sum=0;
        for (size_t j=0;j<n;j++) sum+=row[j]*base[j];
        double scale=m->mass[i]/(1.+sum);
        for (size_t j=0;j<n;j++) shares[j]+=scale*row[j];
    }
    for (size_t j=0;j<n;j++) shares[j]*=base[j];
}
enum { B=16 };
static void grouped_foc(size_t n, size_t firms, const double *restrict ends,
                        const double *restrict q, const double *restrict m,
                        double *restrict out) {
    for (size_t block=0;block<10000/B;block++) {
        size_t left=0;
        for (size_t f=0;f<firms;f++) {
            size_t end=(size_t)ends[f];
            double total[B]={0};
            for (size_t j=left;j<end;j++)
                for (size_t d=0;d<B;d++) total[d]+=q[j]*m[j*B+d];
            for (size_t j=left;j<end;j++)
                for (size_t d=0;d<B;d++) out[j*B+d]=q[j]*(1.-(m[j*B+d]-total[d]));
            left=end;
        }
        m+=n*B;
        out+=n*B;
    }
}
typedef struct { size_t n; double scale; const double *x; size_t *firm; } Column;
static void local_counts(Column c, size_t *count, double *out) {
    size_t left=0,right=0;
    memset(count,0,c.n*sizeof(size_t));
    for (size_t i=0;i<c.n;i++) {
        while (right<c.n && c.x[right]-c.x[i]<c.scale) count[c.firm[right++]]++;
        while (c.x[i]-c.x[left]>=c.scale) count[c.firm[left++]]--;
        size_t own=count[c.firm[i]];
        out[2*i]=own-1;
        out[2*i+1]=right-left-own;
    }
}
int main(int argc,char **argv) {
    if (argc!=2) return 1;
    int dense=strcmp(argv[1],"dense")==0;
    int grouped=strcmp(argv[1],"grouped")==0;
    int local=strcmp(argv[1],"local")==0;
    FILE *f=fopen(local?"target/local.bin":grouped?"target/grouped.bin":dense?"target/dense.bin":"target/panel.bin","rb");
    if (!f || fseek(f,0,SEEK_END)) return 1;
    long length=ftell(f);
    if (length<=0 || length%8) return 1;
    rewind(f);
    double *input=malloc(length);
    if (!input || fread(input,1,length,f)!=(size_t)length) return 1;
    fclose(f);
    const double *p=input,*end=input+length/8;
    size_t count=0,markets=0,n=0;
    Market panel[20];
    Column columns[80];
    size_t *freq=NULL;
    if (local) {
        while (p<end) {
            if (end-p<2 || markets>=80) return 1;
            size_t j=(size_t)*p++;
            double scale=*p++;
            if (!(scale>0) || !j || j>10000 || end-p<(long)(2*j)) return 1;
            size_t *firm=malloc(j*sizeof(size_t));
            if (!firm) return 1;
            for (size_t i=0;i<j;i++) {
                if (!(p[j+i]>=0 && p[j+i]<j) || !isfinite(p[i]) || (i && p[i]<p[i-1])) return 1;
                firm[i]=(size_t)p[j+i];
            }
            columns[markets++]=(Column){j,scale,p,firm};
            if (j>n) n=j;
            p+=2*j;
            count+=2*j;
        }
        freq=malloc(n*sizeof(size_t));
        if (!freq) return 1;
    } else if (grouped) {
        if (end-p<2) return 1;
        n=(size_t)*p++;
        markets=(size_t)*p++;
        if (!n || n>10000 || !markets || markets>n || end-p!=(long)(markets+n+10000*n)) return 1;
        for (size_t i=0;i<markets;i++) if (!(p[i]>0 && p[i]<=n)) return 1;
        count=10000*n;
    } else if (dense) {
        n=(size_t)*p++;
        if (!n || n>10000 || end-p!=(long)(n+n*n+10000*n)) return 1;
        count=10000*n;
    } else {
        while (p<end) {
            if (end-p<2 || markets>=20) return 1;
            size_t j=(size_t)*p++,r=(size_t)*p++;
            if (!j || !r || j>10000 || r>10000 || end-p<(long)(r+r*j+2*j)) return 1;
            panel[markets++]=(Market){j,r,p,p+r,p+r+r*j,p+r+r*j+j};
            p+=r+r*j+2*j;
            if (j>n) n=j;
            count+=j;
        }
    }
    double *out=malloc(count*sizeof(double)),*shares=malloc(n*sizeof(double));
    if (!out || !shares) return 1;
    printf("[");
    for (int trial=0;trial<10;trial++) {
        double start=now();
        if (local) {
            for (int pass=0;pass<64;pass++) {
                double *row=out;
                for (size_t i=0;i<markets;i++) {
                    local_counts(columns[i],freq,row);
                    row+=2*columns[i].n;
                }
                __asm__ volatile("" : : "r"(out) : "memory");
            }
        } else if (grouped) {
            grouped_foc(n,markets,p,p+markets,p+markets+n,out);
        } else if (dense) {
            for (size_t k=0;k<count;k+=n) residual(n,p+n,p+n+n*n+k,p,out+k);
        } else {
            double *base=out;
            for (size_t i=0;i<markets;i++) {
                const Market *m=panel+i;
                memcpy(base,m->initial,m->n*sizeof(double));
                for (size_t step=0;step<16;step++) {
                    integrate(m,base,shares);
                    for (size_t j=0;j<m->n;j++) base[j]*=m->q[j]/shares[j];
                }
                base+=m->n;
            }
        }
        __asm__ volatile("" : : "r"(out) : "memory");
        double ms=now()-start;
        if (trial) printf("%s%.17g",trial==1?"":",",ms);
    }
    printf("]\n");
    f=fopen("target/clang.bin","wb");
    if (!f || fwrite(out,sizeof(double),count,f)!=count || fclose(f)) return 1;
    if (local) for (size_t i=0;i<markets;i++) free(columns[i].firm);
    free(freq);
    free(out); free(shares); free(input);
}
