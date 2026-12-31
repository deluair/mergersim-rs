#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <time.h>
enum {N=150,D=10000};
static double a[N][N],q[N],m[D][N],out[N];
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+1e-9*t.tv_nsec;
}
static void residual(const double *restrict margin) {
    for(int i=0;i<N;i++) {
        double v=0;
        for(int j=0;j<N;j++) v+=a[i][j]*margin[j];
        out[i]=q[i]+v;
    }
}
int main(void) {
    FILE *f=fopen("target/workload.bin","rb");
    if(!f || fread(q,sizeof q,1,f)!=1 || fread(a,sizeof a,1,f)!=1 ||
       fread(m,sizeof m,1,f)!=1 || fgetc(f)!=EOF) return 1;
    fclose(f);
    double checksum=0;
    printf("{\"times\":[");
    for(int trial=0;trial<10;trial++) {
        double start=now(); checksum=0;
        for(int k=0;k<D;k++) {
            residual(m[k]);
            double sum=0;
            for(int j=0;j<N;j++) sum+=out[j];
            checksum+=sum;
        }
        double elapsed=now()-start;
        if(trial) printf("%s%.12g",trial==1?"":",",elapsed);
    }
    printf("],\"checksum\":%.17g}\n",checksum);
}
